"""Official 6-Cohort Right-Censored Survival Loaders, Fold-Local Preprocessor,
Exact IPCW Survival Metrics (Uno C_td, Graf IBS, Uno/Hung-Chiang iAUC), and
Candes, Lei & Ren (JRSS-B 2023) IPCW-Weighted Split-Conformal 90% Lower Bounds.

ZERO TabPFN v2.5. Strictly thread-pinned and portable (no hardcoded user paths).
"""
from __future__ import annotations

import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import pathlib
from typing import Dict, List, Optional, Tuple

import h5py
import numpy as np
import pandas as pd
from scipy.io import arff
from sklearn.model_selection import StratifiedKFold

ROOT = pathlib.Path(__file__).resolve().parent
DATA_DIR = ROOT / "datasets"

COHORT_NAMES = ["support", "metabric", "gbsg", "flchain", "whas500", "nwtco"]


class FoldSurvPreprocessor:
    """Strictly train-fold tabular preprocessor with missingness indicators and PLE bins."""

    def __init__(self, n_ple_bins: int = 8):
        self.n_ple_bins = n_ple_bins
        self.medians: Optional[np.ndarray] = None
        self.miss_cols: Optional[np.ndarray] = None
        self.mean: Optional[np.ndarray] = None
        self.scale: Optional[np.ndarray] = None
        self.keep_cols: Optional[np.ndarray] = None
        self.ple_edges: List[Optional[np.ndarray]] = []

    def fit(self, X_tr: np.ndarray) -> "FoldSurvPreprocessor":
        X = np.asarray(X_tr, dtype=np.float64)
        n, d = X.shape
        self.medians = np.zeros(d, dtype=np.float64)
        miss_flags = np.isnan(X) | ~np.isfinite(X)
        self.miss_cols = np.any(miss_flags, axis=0)
        filled = X.copy()
        for j in range(d):
            fin = ~miss_flags[:, j]
            med = float(np.median(X[fin, j])) if np.any(fin) else 0.0
            self.medians[j] = med
            if not np.all(fin):
                filled[~fin, j] = med

        if np.any(self.miss_cols):
            aug = np.hstack([filled, miss_flags[:, self.miss_cols].astype(np.float64)])
        else:
            aug = filled

        stds = np.std(aug, axis=0)
        keep = stds > 1e-10
        if not np.any(keep):
            keep[0] = True
        self.keep_cols = keep
        Xk = aug[:, keep]

        self.mean = np.mean(Xk, axis=0)
        sc = np.std(Xk, axis=0)
        self.scale = np.where(sc > 1e-8, sc, 1.0)
        Xs = np.clip((Xk - self.mean) / self.scale, -10.0, 10.0)

        ple_qs = np.linspace(0.0, 1.0, self.n_ple_bins + 1)
        self.ple_edges = []
        for j in range(Xs.shape[1]):
            col = Xs[:, j]
            if len(np.unique(col[: min(len(col), 2000)])) <= 4:
                self.ple_edges.append(None)
            else:
                edges = np.unique(np.quantile(col, ple_qs))
                self.ple_edges.append(edges.astype(np.float32) if len(edges) >= 2 else None)
        return self

    def transform_std(self, X_in: np.ndarray) -> np.ndarray:
        X = np.asarray(X_in, dtype=np.float64)
        miss_flags = np.isnan(X) | ~np.isfinite(X)
        filled = X.copy()
        for j in range(X.shape[1]):
            if np.any(miss_flags[:, j]):
                filled[miss_flags[:, j], j] = self.medians[j]
        if np.any(self.miss_cols):
            aug = np.hstack([filled, miss_flags[:, self.miss_cols].astype(np.float64)])
        else:
            aug = filled
        Xk = aug[:, self.keep_cols]
        Xs = (Xk - self.mean) / self.scale
        return np.clip(Xs, -10.0, 10.0).astype(np.float32)

    def transform_ple(self, X_std: np.ndarray) -> np.ndarray:
        parts = []
        for j, edges in enumerate(self.ple_edges):
            col = X_std[:, j]
            if edges is None:
                parts.append(col.reshape(-1, 1))
            else:
                lo_e = edges[:-1]
                hi_e = edges[1:]
                w = np.maximum(hi_e - lo_e, 1e-6)
                ple = np.clip((col[:, None] - lo_e[None, :]) / w[None, :], 0.0, 1.0)
                parts.append(ple)
        return np.hstack(parts).astype(np.float32)


def load_survival_cohort(name: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load exact official right-censored survival cohort returning (X_float32, time_float64, event_int32).
    Strictly excludes all post-baseline / ID / cause-of-death / sampling-indicator leaky columns!
    """
    if name in ("support", "metabric", "gbsg"):
        fname = {
            "support": "support_train_test.h5",
            "metabric": "metabric_IHC4_clinical_train_test.h5",
            "gbsg": "gbsg_cancer_train_test.h5",
        }[name]
        with h5py.File(DATA_DIR / fname, "r") as f:
            X = np.vstack([f["train"]["x"][:], f["test"]["x"][:]]).astype(np.float32)
            t = np.concatenate([f["train"]["t"][:], f["test"]["t"][:]]).astype(np.float64)
            e = np.concatenate([f["train"]["e"][:], f["test"]["e"][:]]).astype(np.int32)
    elif name == "flchain":
        df = pd.read_csv(DATA_DIR / "flchain.csv")
        # Strictly exclude rownames & post-event cause-of-death `chapter`!
        t = df["futime"].to_numpy(dtype=np.float64)
        e = df["death"].to_numpy(dtype=np.int32)
        feat = pd.DataFrame({
            "age": pd.to_numeric(df["age"], errors="coerce"),
            "sex_M": (df["sex"].astype(str) == "M").astype(np.float32),
            "sample_yr": pd.to_numeric(df["sample.yr"], errors="coerce"),
            "kappa": pd.to_numeric(df["kappa"], errors="coerce"),
            "lambda": pd.to_numeric(df["lambda"], errors="coerce"),
            "flc_grp": pd.to_numeric(df["flc.grp"], errors="coerce"),
            "creatinine": pd.to_numeric(df["creatinine"], errors="coerce"),
            "mgus": pd.to_numeric(df["mgus"], errors="coerce"),
            "flc_sum": pd.to_numeric(df["kappa"], errors="coerce") + pd.to_numeric(df["lambda"], errors="coerce"),
            "flc_ratio": np.log1p(np.maximum(pd.to_numeric(df["kappa"], errors="coerce"), 0.0))
                         - np.log1p(np.maximum(pd.to_numeric(df["lambda"], errors="coerce"), 0.0)),
        })
        X = feat.to_numpy(dtype=np.float32)
    elif name == "whas500":
        data, _ = arff.loadarff(DATA_DIR / "whas500.arff")
        df = pd.DataFrame(data)
        for col in df.columns:
            if df[col].dtype == object:
                df[col] = df[col].apply(lambda v: float(v.decode() if isinstance(v, (bytes, bytearray)) else v))
        t = df["lenfol"].to_numpy(dtype=np.float64)
        e = (df["fstat"].to_numpy(dtype=np.float64) > 0.5).astype(np.int32)
        X = df.drop(columns=["lenfol", "fstat"]).to_numpy(dtype=np.float32)
    elif name == "nwtco":
        df = pd.read_csv(DATA_DIR / "nwtco.csv")
        # Strictly exclude rownames, seqno, and case-cohort indicator in.subcohort!
        t = df["edrel"].to_numpy(dtype=np.float64)
        e = df["rel"].to_numpy(dtype=np.int32)
        stage = df["stage"].astype(int)
        feat = pd.DataFrame({
            "instit": pd.to_numeric(df["instit"], errors="coerce"),
            "histol": pd.to_numeric(df["histol"], errors="coerce"),
            "stage": pd.to_numeric(stage, errors="coerce"),
            "stage2": (stage == 2).astype(np.float32),
            "stage3": (stage == 3).astype(np.float32),
            "stage4": (stage == 4).astype(np.float32),
            "study": pd.to_numeric(df["study"], errors="coerce"),
            "age": pd.to_numeric(df["age"], errors="coerce"),
            "age_sq": (pd.to_numeric(df["age"], errors="coerce") / 100.0) ** 2,
            "histol_x_stage": pd.to_numeric(df["histol"], errors="coerce") * pd.to_numeric(stage, errors="coerce"),
        })
        X = feat.to_numpy(dtype=np.float32)
    else:
        raise ValueError(f"Unknown cohort {name}")

    # Ensure strictly positive durations for log-AFT / Breslow stability (preserve exact order)
    t = np.maximum(t, 0.5 if np.max(t) > 50 else 1e-3)
    return X, t, e


def make_event_time_strata(t: np.ndarray, e: np.ndarray) -> np.ndarray:
    """Deterministic event + duration-quartile stratification for 5-fold CV."""
    q = np.clip(np.searchsorted(np.quantile(t, [0.25, 0.50, 0.75]), t), 0, 3)
    return e * 4 + q


def km_estimator_fit(t: np.ndarray, e: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Exact right-continuous Kaplan-Meier step function (times, S(t))."""
    t = np.asarray(t, dtype=np.float64)
    e = np.asarray(e, dtype=np.int32)
    uniq = np.unique(t[e == 1])
    if len(uniq) == 0:
        return np.array([0.0]), np.array([1.0])
    s_vals = np.ones(len(uniq), dtype=np.float64)
    surv = 1.0
    for idx, ut in enumerate(uniq):
        n_risk = float(np.sum(t >= ut))
        d_ev = float(np.sum((t == ut) & (e == 1)))
        if n_risk > 0:
            surv *= (1.0 - d_ev / n_risk)
        s_vals[idx] = surv
    return np.concatenate([[0.0], uniq]), np.concatenate([[1.0], s_vals])


def km_eval(km_t: np.ndarray, km_s: np.ndarray, query_t: np.ndarray) -> np.ndarray:
    """Evaluate right-continuous Kaplan-Meier curve at query_t."""
    q = np.asarray(query_t, dtype=np.float64)
    idx = np.searchsorted(km_t, q, side="right") - 1
    idx = np.clip(idx, 0, len(km_s) - 1)
    return km_s[idx]


def breslow_baseline_fit(t: np.ndarray, e: np.ndarray, eta: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Exact Breslow cumulative baseline hazard H_0(t) given train linear predictors eta."""
    t = np.asarray(t, dtype=np.float64)
    e = np.asarray(e, dtype=np.int32)
    exp_eta = np.exp(np.clip(np.asarray(eta, dtype=np.float64), -15.0, 15.0))
    order = np.argsort(t, kind="mergesort")
    ts = t[order]
    es = e[order]
    ex = exp_eta[order]

    # Reverse cumulative sum of exp(eta) for risk sets
    risk_sum = np.cumsum(ex[::-1])[::-1]
    ev_times = np.unique(ts[es == 1])
    if len(ev_times) == 0:
        return np.array([0.0]), np.array([0.0])

    H0 = np.zeros(len(ev_times), dtype=np.float64)
    cum = 0.0
    for idx, ut in enumerate(ev_times):
        first_pos = int(np.searchsorted(ts, ut, side="left"))
        d_ev = float(np.sum((ts == ut) & (es == 1)))
        denom = max(float(risk_sum[first_pos]), 1e-12)
        cum += d_ev / denom
        H0[idx] = cum
    return np.concatenate([[0.0], ev_times]), np.concatenate([[0.0], H0])


def breslow_predict_survival(
    h_t: np.ndarray, h_val: np.ndarray, eta: np.ndarray, eval_grid: np.ndarray
) -> np.ndarray:
    """Predict survival matrix S(t | x) of shape (n, len(eval_grid)) from Breslow H_0(t) and eta."""
    idx = np.searchsorted(h_t, eval_grid, side="right") - 1
    idx = np.clip(idx, 0, len(h_val) - 1)
    H_grid = h_val[idx]  # (G,)
    exp_eta = np.exp(np.clip(np.asarray(eta, dtype=np.float64), -15.0, 15.0))
    S = np.exp(-np.outer(exp_eta, H_grid))
    return np.clip(S, 1e-6, 1.0)


def make_eval_grid(t_tr: np.ndarray, e_tr: np.ndarray, n_grid: int = 20) -> np.ndarray:
    """Strictly train-derived 20-quantile evaluation time grid [q_0.05 .. q_0.85] of event times."""
    ev_t = t_tr[e_tr == 1]
    qs = np.linspace(0.05, 0.85, n_grid)
    grid = np.quantile(ev_t, qs)
    # Ensure strictly increasing unique grid points
    grid = np.unique(grid)
    if len(grid) < 5:
        grid = np.linspace(float(np.min(ev_t)), float(np.quantile(ev_t, 0.85)), n_grid)
    return grid.astype(np.float64)


def compute_ipcw_ibs(
    t_tr: np.ndarray,
    e_tr: np.ndarray,
    t_te: np.ndarray,
    e_te: np.ndarray,
    S_te: np.ndarray,
    eval_grid: np.ndarray,
) -> float:
    """Exact Graf (1999) IPCW Integrated Brier Score with censoring KM G(t) strictly fit on train fold."""
    # Censoring survival G(t) = P(C > t) fit strictly on train fold (censoring event = 1 - e_tr)
    g_t, g_s = km_estimator_fit(t_tr, 1 - e_tr)
    G_T = np.maximum(km_eval(g_t, g_s, t_te), 0.05)  # (n_te,)
    G_grid = np.maximum(km_eval(g_t, g_s, eval_grid), 0.05)  # (G,)

    bs_list = np.zeros(len(eval_grid), dtype=np.float64)
    for j, tau in enumerate(eval_grid):
        s_j = np.clip(S_te[:, j], 0.0, 1.0)
        m_ev = (t_te <= tau) & (e_te == 1)
        m_alive = t_te > tau
        term1 = np.where(m_ev, (s_j ** 2) / G_T, 0.0)
        term2 = np.where(m_alive, ((1.0 - s_j) ** 2) / G_grid[j], 0.0)
        bs_list[j] = float(np.mean(term1 + term2))

    span = max(float(eval_grid[-1] - eval_grid[0]), 1e-8)
    return float(np.trapezoid(bs_list, eval_grid) / span)


def compute_uno_c_index(
    t_tr: np.ndarray,
    e_tr: np.ndarray,
    t_te: np.ndarray,
    e_te: np.ndarray,
    risk_te: np.ndarray,
    tau_max: Optional[float] = None,
) -> float:
    """Exact Uno et al. (2011) IPCW C-Index with censoring KM G(t) strictly fit on train fold."""
    g_t, g_s = km_estimator_fit(t_tr, 1 - e_tr)
    if tau_max is None:
        tau_max = float(np.quantile(t_tr[e_tr == 1], 0.90))
    G_T = np.maximum(km_eval(g_t, g_s, t_te), 0.05)
    inv_g2 = 1.0 / (G_T ** 2)

    ev_idx = np.where((e_te == 1) & (t_te <= tau_max))[0]
    if len(ev_idx) == 0:
        return 0.5

    # Vectorized chunked pair counting (fast even on n_te = 2,000!)
    num = 0.0
    den = 0.0
    t_all = t_te
    r_all = np.asarray(risk_te, dtype=np.float64)
    chunk = 256
    for st in range(0, len(ev_idx), chunk):
        bi = ev_idx[st : st + chunk]
        ti = t_all[bi][:, None]          # (B, 1)
        ri = r_all[bi][:, None]          # (B, 1)
        wi = inv_g2[bi][:, None]         # (B, 1)
        comp = ti < t_all[None, :]       # (B, N)
        gt = (ri > r_all[None, :]) & comp
        eq = (ri == r_all[None, :]) & comp
        num += float(np.sum(wi * (gt.astype(np.float64) + 0.5 * eq.astype(np.float64))))
        den += float(np.sum(wi * comp.astype(np.float64)))
    return float(num / max(den, 1e-12))


def compute_ipcw_iauc(
    t_tr: np.ndarray,
    e_tr: np.ndarray,
    t_te: np.ndarray,
    e_te: np.ndarray,
    S_te: np.ndarray,
    eval_grid: np.ndarray,
) -> float:
    """Exact Uno/Hung-Chiang IPCW Integrated Time-Dependent AUC across eval_grid."""
    g_t, g_s = km_estimator_fit(t_tr, 1 - e_tr)
    G_T = np.maximum(km_eval(g_t, g_s, t_te), 0.05)

    aucs = []
    weights = []
    s_km_t, s_km_v = km_estimator_fit(t_tr, e_tr)
    for j, tau in enumerate(eval_grid):
        cases = np.where((t_te <= tau) & (e_te == 1))[0]
        ctrls = np.where(t_te > tau)[0]
        if len(cases) < 3 or len(ctrls) < 3:
            continue
        r_cases = 1.0 - S_te[cases, j]
        r_ctrls = 1.0 - S_te[ctrls, j]
        w_cases = 1.0 / G_T[cases]
        # Weighted concordance between cases and controls at horizon tau
        diff = r_cases[:, None] - r_ctrls[None, :]
        con = (diff > 0).astype(np.float64) + 0.5 * (diff == 0).astype(np.float64)
        auc_j = float(np.sum(w_cases[:, None] * con) / (np.sum(w_cases) * len(ctrls)))
        aucs.append(auc_j)
        # Weight by event density f(tau) ~ delta S_KM (standard Uno weighting)
        w_j = float(max(km_eval(s_km_t, s_km_v, np.array([tau]))[0], 0.05))
        weights.append(w_j)
    if not aucs:
        return 0.5
    return float(np.average(aucs, weights=weights))


def survival_curve_at_times(S_grid: np.ndarray, eval_grid: np.ndarray, query_t: np.ndarray) -> np.ndarray:
    """Linearly interpolate survival probability S_i(query_t_i) for each subject i from S_grid."""
    n = len(query_t)
    t_ext = np.concatenate([[0.0], eval_grid, [eval_grid[-1] * 2.5 + 1.0]])
    S_ext = np.hstack([np.ones((n, 1)), S_grid, np.zeros((n, 1))])
    out = np.zeros(n, dtype=np.float64)
    for i in range(n):
        out[i] = float(np.interp(query_t[i], t_ext, S_ext[i]))
    return np.clip(out, 0.0, 1.0)


def invert_survival_lower_bound(S_grid: np.ndarray, eval_grid: np.ndarray, p_star: float) -> np.ndarray:
    """Invert S_i(t) >= p_star -> largest t >= 0 with S_i(t) >= p_star (monotone non-negative LPB)."""
    n = S_grid.shape[0]
    t_ext = np.concatenate([[0.0], eval_grid, [eval_grid[-1] * 2.5 + 1.0]])
    S_ext = np.hstack([np.ones((n, 1)), S_grid, np.zeros((n, 1))])
    lpb = np.zeros(n, dtype=np.float64)
    for i in range(n):
        # Enforce monotone non-increasing curve
        s_mono = np.minimum.accumulate(S_ext[i])
        if p_star >= 1.0:
            lpb[i] = 0.0
        elif p_star <= s_mono[-1]:
            lpb[i] = float(t_ext[-1])
        else:
            # Flip arrays since np.interp expects ascending x
            lpb[i] = float(np.interp(p_star, s_mono[::-1], t_ext[::-1]))
    return np.maximum(lpb, 0.0)


def candes_lei_ren_conformal_lpb(
    t_fit: np.ndarray,
    e_fit: np.ndarray,
    t_cal: np.ndarray,
    e_cal: np.ndarray,
    S_cal: np.ndarray,
    S_te: np.ndarray,
    eval_grid: np.ndarray,
    alpha: float = 0.10,
) -> Dict[str, np.ndarray]:
    """Exact Candes, Lei & Ren (JRSS-B 2023) IPCW-Weighted Split-Conformal 90% Survival Lower Bound:
      - Computes probability-space non-conformity score U_i = S_hat(T_i | X_i) on observed cal events
      - Reweights each cal event by IPCW density ratio w_i = 1 / max(G_fit(T_i), 0.05)
      - Computes weighted (1 - alpha) quantile p_star and inverts L_hat(x) = sup{t: S_hat(t|x) >= p_star}
      - Compares head-to-head against Unweighted Split-Conformal (w_i = 1) and Parametric 10%-Quantile LPB!
    """
    g_t, g_s = km_estimator_fit(t_fit, 1 - e_fit)
    ev_mask = e_cal == 1
    t_ev = t_cal[ev_mask]
    S_ev = S_cal[ev_mask]

    u_scores = survival_curve_at_times(S_ev, eval_grid, t_ev)  # Higher U_i = earlier event
    w_ipcw = 1.0 / np.maximum(km_eval(g_t, g_s, t_ev), 0.05)

    def w_quantile(vals: np.ndarray, weights: np.ndarray, q: float) -> float:
        order = np.argsort(vals)
        vs, ws = vals[order], weights[order]
        w_tot = float(np.sum(ws)) + float(np.max(ws))
        cdf = np.cumsum(ws) / w_tot
        idx = min(int(np.searchsorted(cdf, q, side="left")), len(vs) - 1)
        return float(vs[idx])

    p_clr = w_quantile(u_scores, w_ipcw, 1.0 - alpha)
    p_unw = w_quantile(u_scores, np.ones_like(w_ipcw), 1.0 - alpha)
    p_raw = 1.0 - alpha  # Naive uncalibrated 90% survival probability threshold S(t|x) = 0.90

    return {
        "lpb_clr_ipcw": invert_survival_lower_bound(S_te, eval_grid, p_clr),
        "lpb_unweighted": invert_survival_lower_bound(S_te, eval_grid, p_unw),
        "lpb_raw_quantile": invert_survival_lower_bound(S_te, eval_grid, p_raw),
        "p_star_clr": float(p_clr),
        "p_star_unw": float(p_unw),
    }


def eval_censored_lpb_coverage(
    t_tr: np.ndarray, e_tr: np.ndarray, t_te: np.ndarray, e_te: np.ndarray, lpb: np.ndarray
) -> Dict[str, float]:
    """Evaluate exact IPCW-estimated coverage P(T_test >= LPB) under right-censoring + uncensored coverage & median LPB."""
    g_t, g_s = km_estimator_fit(t_tr, 1 - e_tr)
    ev = e_te == 1
    w_ev = 1.0 / np.maximum(km_eval(g_t, g_s, t_te[ev]), 0.05)
    covered_ev = (t_te[ev] >= lpb[ev]).astype(np.float64)
    # Exact IPCW Horvitz-Thompson estimate of marginal P(T >= LPB(X))
    ipcw_cov = float(np.sum(w_ev * covered_ev) / max(np.sum(w_ev), 1e-12))
    # Also exact lower/upper observable bounds across ALL test subjects (censored at C_i >= LPB_i are provably covered!)
    provably_covered = np.mean(t_te >= lpb)
    return {
        "ipcw_coverage_90": round(ipcw_cov, 6),
        "uncensored_coverage": round(float(np.mean(covered_ev)), 6),
        "provable_min_coverage": round(float(provably_covered), 6),
        "median_lpb": round(float(np.median(lpb)), 4),
        "mean_lpb": round(float(np.mean(lpb)), 4),
    }
