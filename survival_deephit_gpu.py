"""Dedicated PyTorch CUDA RTX 4060 runner (zero LightGBM import to avoid Windows OpenMP contention!)
for Discrete-Time Multi-Task Logistic Hazard / DeepHit Neural Survival Network across ALL 6
official right-censored survival cohorts (SUPPORT, METABRIC, GBSG, FLCHAIN, WHAS500, NWTCO;
25,411 subjects, 5-fold event-stratified CV, strictly fold-local PLE + inner 3-fold OOF for stacking).
"""
from __future__ import annotations

import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import gc
import pathlib
import sys
import time
from typing import Tuple

import numpy as np
import torch
import torch.nn as nn
from sklearn.model_selection import StratifiedKFold

ROOT = pathlib.Path(__file__).resolve().parent
OOF_DIR = ROOT / "oof"
OOF_DIR.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROOT))

from survival_data import (
    COHORT_NAMES,
    FoldSurvPreprocessor,
    compute_ipcw_ibs,
    compute_uno_c_index,
    load_survival_cohort,
    make_eval_grid,
    make_event_time_strata,
)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class DeepHitNet(nn.Module):
    """Residual Multi-Task Discrete-Time Logistic Hazard Network (DeepHit / Nnet-survival)."""

    def __init__(self, d_in: int, n_bins: int, width: int = 128):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(d_in, width), nn.LayerNorm(width), nn.SiLU())
        self.res1 = nn.Sequential(
            nn.Linear(width, width), nn.LayerNorm(width), nn.SiLU(), nn.Dropout(0.20),
            nn.Linear(width, width), nn.Dropout(0.10),
        )
        self.res2 = nn.Sequential(
            nn.Linear(width, width), nn.LayerNorm(width), nn.SiLU(), nn.Dropout(0.20),
            nn.Linear(width, width), nn.Dropout(0.10),
        )
        self.head = nn.Sequential(nn.LayerNorm(width), nn.SiLU(), nn.Linear(width, n_bins))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.inp(x)
        h = h + self.res1(h)
        h = h + self.res2(h)
        return self.head(h)  # Discrete-time log-odds hazard logits per bin


def fit_predict_deephit(
    X_tr: np.ndarray,
    t_tr: np.ndarray,
    e_tr: np.ndarray,
    X_ev: np.ndarray,
    eval_grid: np.ndarray,
    seed: int = 42,
    epochs: int = 45,
) -> np.ndarray:
    """Fit discrete-time logistic hazard + pairwise ranking DeepHit strictly on (X_tr, t_tr, e_tr)
    and return survival matrix S(t | x) of shape (len(X_ev), len(eval_grid)).
    """
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    np.random.seed(seed)

    # Discretize onto 24 strictly train-quantile bins spanning [0, max_t]
    ev_t = t_tr[e_tr == 1]
    edges = np.unique(np.quantile(ev_t, np.linspace(0.02, 0.96, 24)))
    if len(edges) < 6:
        edges = np.linspace(float(np.min(ev_t)), float(np.max(ev_t)), 16)
    n_bins = len(edges)
    # Bin index k in {0, ..., n_bins-1} where event/censoring occurs
    bin_idx = np.clip(np.searchsorted(edges, t_tr, side="right") - 1, 0, n_bins - 1)

    # Exact discrete-time censored hazard target & mask:
    # For each subject i with bin b_i:
    #   For bins k < b_i: alive -> y=0, mask=1
    #   For bin k == b_i: if event==1 -> y=1, mask=1; if censored (event==0) -> alive through b_i (if t >= edges[b_i]) or masked
    n = len(t_tr)
    y_mat = np.zeros((n, n_bins), dtype=np.float32)
    m_mat = np.zeros((n, n_bins), dtype=np.float32)
    for i in range(n):
        bi = int(bin_idx[i])
        if e_tr[i] == 1:
            m_mat[i, : bi + 1] = 1.0
            y_mat[i, bi] = 1.0
        else:
            # Censored at t_i: known alive for all bins whose right edge <= t_i
            m_mat[i, : bi + 1] = 1.0

    model = DeepHitNet(X_tr.shape[1], n_bins, width=128 if n >= 1500 else 96).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=2e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-4)

    Xt = torch.from_numpy(X_tr.astype(np.float32)).to(DEVICE)
    Yt = torch.from_numpy(y_mat).to(DEVICE)
    Mt = torch.from_numpy(m_mat).to(DEVICE)
    Tt = torch.from_numpy(t_tr.astype(np.float32)).to(DEVICE)
    Et = torch.from_numpy(e_tr.astype(np.float32)).to(DEVICE)

    bs = min(512, max(64, n // 8))
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(n, device=DEVICE)
        for st in range(0, n, bs):
            idx = perm[st : st + bs]
            xb, yb, mb, tb, eb = Xt[idx], Yt[idx], Mt[idx], Tt[idx], Et[idx]
            opt.zero_grad(set_to_none=True)
            logits = model(xb)
            bce = nn.functional.binary_cross_entropy_with_logits(logits, yb, reduction="none")
            loss_nll = torch.sum(bce * mb) / torch.clamp(torch.sum(mb), min=1.0)

            # DeepHit pairwise concordance ranking loss on risk = mean cumulative failure prob
            haz = torch.sigmoid(logits)
            surv = torch.cumprod(1.0 - haz + 1e-7, dim=1)
            risk = 1.0 - surv.mean(dim=1)  # (B,)
            # Comparable pairs (i, j): e_i == 1 and t_i < t_j
            comp = (eb[:, None] > 0.5) & (tb[:, None] < tb[None, :])
            if comp.any():
                diff_r = risk[:, None] - risk[None, :]
                rank_loss = torch.mean(torch.exp(-diff_r[comp] / 0.15))
            else:
                rank_loss = torch.tensor(0.0, device=DEVICE)

            loss = loss_nll + 0.08 * rank_loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

    model.eval()
    surv_bins = []
    with torch.no_grad():
        for st in range(0, len(X_ev), 4096):
            xb = torch.from_numpy(X_ev[st : st + 4096].astype(np.float32)).to(DEVICE)
            haz = torch.sigmoid(model(xb))
            s = torch.cumprod(1.0 - haz + 1e-7, dim=1)
            surv_bins.append(s.cpu().numpy())
    S_bins = np.vstack(surv_bins).astype(np.float64)

    # Interpolate from discrete bin edges onto exact eval_grid
    t_ext = np.concatenate([[0.0], edges, [edges[-1] * 2.5 + 1.0]])
    S_ext = np.hstack([np.ones((len(X_ev), 1)), S_bins, np.zeros((len(X_ev), 1))])
    S_out = np.zeros((len(X_ev), len(eval_grid)), dtype=np.float64)
    for i in range(len(X_ev)):
        S_out[i] = np.interp(eval_grid, t_ext, np.minimum.accumulate(S_ext[i]))

    del model, opt, sched, Xt, Yt, Mt, Tt, Et
    if DEVICE.type == "cuda":
        torch.cuda.empty_cache()
    return np.clip(S_out, 1e-6, 1.0)


def main():
    print(f"[INFO] PyTorch CUDA: {torch.cuda.is_available()} | {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}", flush=True)
    t_all = time.time()

    for name in COHORT_NAMES:
        out_npz = OOF_DIR / f"deephit_{name}.npz"
        if out_npz.exists():
            print(f"[SKIP] {out_npz.name} exists", flush=True)
            continue

        t0 = time.time()
        X, t, e = load_survival_cohort(name)
        strata = make_event_time_strata(t, e)
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

        save_d = {}
        c_list, ibs_list = [], []
        epochs = 55 if len(t) <= 2500 else 38

        for f_idx, (tr_idx, te_idx) in enumerate(skf.split(X, strata)):
            X_tr_raw, t_tr, e_tr = X[tr_idx], t[tr_idx], e[tr_idx]
            X_te_raw, t_te, e_te = X[te_idx], t[te_idx], e[te_idx]

            # Deterministic 80/20 split inside outer train fold for exact split-conformal calibration!
            rng_sp = np.random.default_rng(700 + f_idx)
            perm = rng_sp.permutation(len(tr_idx))
            n_cal = max(30, int(0.20 * len(tr_idx)))
            cal_loc = perm[:n_cal]
            fit_loc = perm[n_cal:]

            eval_grid = make_eval_grid(t_tr[fit_loc], e_tr[fit_loc], n_grid=20)
            save_d[f"grid_f{f_idx}"] = eval_grid

            # Inner 3-fold OOF strictly inside fit_loc for IBS simplex stacking
            in_strata = make_event_time_strata(t_tr[fit_loc], e_tr[fit_loc])
            skf_in = StratifiedKFold(n_splits=3, shuffle=True, random_state=42 + f_idx)
            S_in_oof = np.zeros((len(fit_loc), len(eval_grid)), dtype=np.float64)
            for k, (itr, iva) in enumerate(skf_in.split(X_tr_raw[fit_loc], in_strata)):
                prep_i = FoldSurvPreprocessor(n_ple_bins=8).fit(X_tr_raw[fit_loc][itr])
                Xit = prep_i.transform_ple(prep_i.transform_std(X_tr_raw[fit_loc][itr]))
                Xiv = prep_i.transform_ple(prep_i.transform_std(X_tr_raw[fit_loc][iva]))
                S_in_oof[iva] = fit_predict_deephit(
                    Xit, t_tr[fit_loc][itr], e_tr[fit_loc][itr], Xiv, eval_grid,
                    seed=100 + f_idx * 17 + k, epochs=epochs,
                )

            # Full fit_loc -> score cal_loc & outer test (2-seed ensemble for low neural variance)
            prep_f = FoldSurvPreprocessor(n_ple_bins=8).fit(X_tr_raw[fit_loc])
            Xf = prep_f.transform_ple(prep_f.transform_std(X_tr_raw[fit_loc]))
            Xc = prep_f.transform_ple(prep_f.transform_std(X_tr_raw[cal_loc]))
            Xe = prep_f.transform_ple(prep_f.transform_std(X_te_raw))
            X_ce = np.vstack([Xc, Xe])

            S1 = fit_predict_deephit(Xf, t_tr[fit_loc], e_tr[fit_loc], X_ce, eval_grid, seed=200 + f_idx, epochs=epochs)
            S2 = fit_predict_deephit(Xf, t_tr[fit_loc], e_tr[fit_loc], X_ce, eval_grid, seed=300 + f_idx, epochs=epochs)
            S_ce = 0.5 * (S1 + S2)
            S_cal = S_ce[: len(Xc)]
            S_te = S_ce[len(Xc) :]

            save_d[f"S_oof_f{f_idx}"] = S_in_oof.astype(np.float64)
            save_d[f"S_cal_f{f_idx}"] = S_cal.astype(np.float64)
            save_d[f"S_te_f{f_idx}"] = S_te.astype(np.float64)

            risk_te = 1.0 - np.mean(S_te, axis=1)
            c_td = compute_uno_c_index(t_tr[fit_loc], e_tr[fit_loc], t_te, e_te, risk_te)
            ibs = compute_ipcw_ibs(t_tr[fit_loc], e_tr[fit_loc], t_te, e_te, S_te, eval_grid)
            c_list.append(c_td)
            ibs_list.append(ibs)

        np.savez_compressed(out_npz, **save_d)
        print(
            f"[DONE] DeepHit {name:10s} (N={len(t):5,d}) | Uno C_td={np.mean(c_list):.4f} | "
            f"IBS={np.mean(ibs_list):.4f} ({time.time()-t0:.1f}s)",
            flush=True,
        )
        gc.collect()

    print(f"[ALL DONE] All 6 DeepHit-PyTorch survival cohorts finished in {(time.time()-t_all)/60.0:.2f} min", flush=True)


if __name__ == "__main__":
    main()
