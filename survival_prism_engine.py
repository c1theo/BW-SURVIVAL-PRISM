"""BW-SURVIVAL-PRISM Clean-Room Survival Engine (CPU-only, Zero torch, Zero TabPFN v2.5).

Implements 5 orthogonal commercial-safe survival families (+ DeepHit from CUDA archive):
  1. Kaplan_Meier: non-parametric baseline
  2. CoxPH_ElasticNet: exact Breslow partial likelihood + smoothed ElasticNet L-BFGS-B + Breslow H0(t)
  3. RSF_ExtraTrees: Random Survival Forest (Martingale-residual splits + leaf-level KM curves)
  4. XGBoost_AFT: native XGBoost survival:aft with log-normal AFT survival curves S(t|x)
  5. LightGBM_Cox: native LightGBM with exact O(n log n) Breslow Cox partial-likelihood custom objective
  6. CatBoost_Cox: native CatBoost loss_function='Cox' + exact Breslow H0(t)
  7. DeepHit_PyTorch: loaded from precomputed CUDA oof/deephit_{cohort}.npz
  8. Ablation_EqualSurvivalAvg: equal 1/6 survival curve average
  9. BW_SURVIVAL_PRISM: strictly inside-fold OOF IPCW Integrated Brier Score (IBS) convex simplex
     stacking across all 6 survival families + exact Candes, Lei & Ren (JRSS-B 2023) IPCW-weighted
     split-conformal 90% survival lower bounds.
"""
from __future__ import annotations

import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import warnings
from typing import Dict, List, Tuple

import lightgbm as lgb
import numpy as np
import xgboost as xgb
from catboost import CatBoostRegressor
from scipy.optimize import minimize
from scipy.special import erf
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.model_selection import StratifiedKFold

from survival_data import (
    FoldSurvPreprocessor,
    breslow_baseline_fit,
    breslow_predict_survival,
    candes_lei_ren_conformal_lpb,
    km_estimator_fit,
    km_eval,
    make_event_time_strata,
)

warnings.filterwarnings("ignore")

BASE_FAMILIES = [
    "CoxPH_ElasticNet",
    "RSF_ExtraTrees",
    "XGBoost_AFT",
    "LightGBM_Cox",
    "CatBoost_Cox",
    "DeepHit_PyTorch",
]

ALL_SURV_ARMS = [
    "Kaplan_Meier",
    "CoxPH_ElasticNet",
    "RSF_ExtraTrees",
    "XGBoost_AFT",
    "LightGBM_Cox",
    "CatBoost_Cox",
    "DeepHit_PyTorch",
    "Ablation_EqualSurvivalAvg",
    "BW_SURVIVAL_PRISM",
]


def _cox_breslow_grad_hess(eta: np.ndarray, t: np.ndarray, e: np.ndarray) -> Tuple[float, np.ndarray, np.ndarray]:
    """Exact O(n log n) Breslow negative partial log-likelihood, gradient, and diagonal Hessian."""
    n = len(t)
    order = np.argsort(t, kind="mergesort")
    ts = t[order]
    es = e[order].astype(np.float64)
    et = np.clip(eta[order], -15.0, 15.0)
    exp_et = np.exp(et)

    # Risk set sums R_k = sum_{j: t_j >= t_k} exp(eta_j) (handle ties via first occurrence of each time)
    rev_cumsum = np.cumsum(exp_et[::-1])[::-1]
    # Tie handling: all equal times share the risk set starting at the FIRST index of that time
    _, first_idx, inv = np.unique(ts, return_index=True, return_inverse=True)
    risk_at_i = rev_cumsum[first_idx[inv]]
    risk_at_i = np.maximum(risk_at_i, 1e-12)

    # Negative partial log-likelihood (normalized by n_events)
    n_ev = max(float(np.sum(es)), 1.0)
    nll = float(-np.sum(es * (et - np.log(risk_at_i))) / n_ev)

    # Exact Breslow gradient wrt eta_i: exp(eta_i) * sum_{k: t_k <= t_i} (e_k / R_k) - e_i
    # With ties, all subjects with t_i == u include all events at t_k <= u
    ev_over_r = es / risk_at_i
    # Sum ev_over_r per unique time, then cumulative sum, then map back via inv
    ev_per_t = np.bincount(inv, weights=ev_over_r, minlength=len(first_idx))
    cum_h0 = np.cumsum(ev_per_t)[inv]
    cum_h0_sq = np.cumsum(np.bincount(inv, weights=es / (risk_at_i ** 2), minlength=len(first_idx)))[inv]

    g_sorted = (exp_et * cum_h0 - es) / n_ev
    h_sorted = np.maximum((exp_et * cum_h0 - (exp_et ** 2) * cum_h0_sq) / n_ev, 1e-6)

    grad = np.zeros(n, dtype=np.float64)
    hess = np.zeros(n, dtype=np.float64)
    grad[order] = g_sorted
    hess[order] = h_sorted
    return nll, grad, hess


def fit_predict_coxph_enet(
    X_tr: np.ndarray, t_tr: np.ndarray, e_tr: np.ndarray, X_ev: np.ndarray, eval_grid: np.ndarray
) -> np.ndarray:
    """Clean-room Penalized CoxPH-ElasticNet (L-BFGS-B exact Breslow partial likelihood) + Breslow H0(t)."""
    d = X_tr.shape[1]
    X64 = X_tr.astype(np.float64)
    l2 = 0.05
    l1 = 0.005

    def obj(beta: np.ndarray):
        eta = X64 @ beta
        nll, g_eta, _ = _cox_breslow_grad_hess(eta, t_tr, e_tr)
        pen = 0.5 * l2 * float(np.sum(beta ** 2)) + l1 * float(np.sum(np.sqrt(beta ** 2 + 1e-6)))
        grad = X64.T @ g_eta + l2 * beta + l1 * (beta / np.sqrt(beta ** 2 + 1e-6))
        return nll + pen, grad

    res = minimize(obj, np.zeros(d, dtype=np.float64), jac=True, method="L-BFGS-B", options={"maxiter": 200})
    beta = res.x
    eta_tr = X64 @ beta
    eta_ev = X_ev.astype(np.float64) @ beta
    h_t, h_v = breslow_baseline_fit(t_tr, e_tr, eta_tr)
    return breslow_predict_survival(h_t, h_v, eta_ev, eval_grid)


def fit_predict_rsf(
    X_tr: np.ndarray, t_tr: np.ndarray, e_tr: np.ndarray, X_ev: np.ndarray, eval_grid: np.ndarray, seed: int = 42
) -> np.ndarray:
    """Clean-Room Random Survival Forest (Extra-Survival-Trees):
    Splits trees on exact Martingale residuals M_i = E_i - H_NA(T_i), then computes exact
    leaf-level Kaplan-Meier survival curves on eval_grid averaged across all trees (genuine NPH!).
    """
    n = len(t_tr)
    # Nelson-Aalen cumulative hazard H_NA(T_i) for Martingale splitting targets
    km_t, km_s = km_estimator_fit(t_tr, e_tr)
    H_na = -np.log(np.maximum(km_eval(km_t, km_s, t_tr), 1e-4))
    martingale = e_tr.astype(np.float64) - H_na

    n_trees = 120
    min_leaf = max(15, min(50, n // 40))
    rf = ExtraTreesRegressor(
        n_estimators=n_trees,
        max_depth=10,
        min_samples_leaf=min_leaf,
        max_features=0.75,
        random_state=seed,
        n_jobs=1,
    )
    rf.fit(X_tr, martingale)

    tr_leaves = rf.apply(X_tr)  # (n_tr, n_trees)
    ev_leaves = rf.apply(X_ev)  # (n_ev, n_trees)
    G = len(eval_grid)
    S_acc = np.zeros((len(X_ev), G), dtype=np.float64)
    pop_s = km_eval(km_t, km_s, eval_grid)

    for tr_i in range(n_trees):
        tl = tr_leaves[:, tr_i]
        el = ev_leaves[:, tr_i]
        # Build exact leaf-level KM curves for every leaf present in this tree
        uniq_leaves = np.unique(tl)
        leaf_curves = np.empty((len(uniq_leaves), G), dtype=np.float64)
        for li, lid in enumerate(uniq_leaves):
            m = tl == lid
            lt, ls = km_estimator_fit(t_tr[m], e_tr[m])
            leaf_curves[li] = km_eval(lt, ls, eval_grid)
        pos = np.searchsorted(uniq_leaves, el)
        in_set = (pos < len(uniq_leaves)) & (uniq_leaves[np.minimum(pos, len(uniq_leaves) - 1)] == el)
        idx_safe = np.minimum(pos, len(uniq_leaves) - 1)
        S_acc += np.where(in_set[:, None], leaf_curves[idx_safe], pop_s[None, :])

    return np.clip(S_acc / float(n_trees), 1e-6, 1.0)


def fit_predict_xgboost_aft(
    X_tr: np.ndarray, t_tr: np.ndarray, e_tr: np.ndarray, X_ev: np.ndarray, eval_grid: np.ndarray, seed: int = 42
) -> np.ndarray:
    """Native XGBoost Accelerated Failure Time (survival:aft, log-normal) with exact train-calibrated sigma."""
    lower = t_tr.astype(np.float64)
    upper = np.where(e_tr == 1, t_tr, np.inf).astype(np.float64)

    dtr = xgb.DMatrix(X_tr)
    dtr.set_float_info("label_lower_bound", lower)
    dtr.set_float_info("label_upper_bound", upper)
    dev = xgb.DMatrix(X_ev)

    # Estimate scale sigma strictly on train log-durations of events
    log_t_ev = np.log(np.maximum(t_tr[e_tr == 1], 1e-4))
    sigma_init = float(np.clip(np.std(log_t_ev) * 0.85, 0.4, 2.5))

    params = {
        "objective": "survival:aft",
        "eval_metric": "aft-nloglik",
        "aft_loss_distribution": "normal",
        "aft_loss_distribution_scale": sigma_init,
        "tree_method": "hist",
        "learning_rate": 0.04,
        "max_depth": 4,
        "min_child_weight": max(5.0, len(t_tr) / 150.0),
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "reg_lambda": 4.0,
        "seed": seed,
        "nthread": 1,
        "verbosity": 0,
    }
    bst = xgb.train(params, dtr, num_boost_round=160)
    pred_tr = np.maximum(bst.predict(dtr).astype(np.float64), 1e-6)
    pred_ev = np.maximum(bst.predict(dev).astype(np.float64), 1e-6)

    # Calibrate AFT scale sigma strictly on train censored log-likelihood (1D golden/L-BFGS)
    log_mu_tr = np.log(pred_tr)
    log_t_tr = np.log(np.maximum(t_tr, 1e-6))

    def aft_nll(log_sig: np.ndarray) -> float:
        sig = float(np.exp(np.clip(log_sig[0], -2.0, 2.0)))
        z = (log_t_tr - log_mu_tr) / sig
        # Normal pdf for events, survival 1 - Phi(z) for censored
        ev_nll = 0.5 * (z ** 2) + np.log(sig)
        surv_p = np.clip(0.5 * (1.0 - erf(z / np.sqrt(2.0))), 1e-9, 1.0)
        cens_nll = -np.log(surv_p)
        return float(np.mean(np.where(e_tr == 1, ev_nll, cens_nll)))

    opt = minimize(aft_nll, np.array([np.log(sigma_init)]), method="Nelder-Mead", options={"maxiter": 80})
    sig_hat = float(np.exp(np.clip(opt.x[0], -2.0, 2.0)))

    log_mu_ev = np.log(pred_ev)
    log_grid = np.log(np.maximum(eval_grid, 1e-6))
    Z = (log_grid[None, :] - log_mu_ev[:, None]) / sig_hat
    S_ev = 0.5 * (1.0 - erf(Z / np.sqrt(2.0)))
    return np.clip(S_ev, 1e-6, 1.0)


def fit_predict_lightgbm_cox(
    X_tr: np.ndarray, t_tr: np.ndarray, e_tr: np.ndarray, X_ev: np.ndarray, eval_grid: np.ndarray, seed: int = 42
) -> np.ndarray:
    """Native LightGBM with exact O(n log n) Breslow Cox partial-likelihood custom objective + Breslow H0(t)."""
    n_ev = max(float(np.sum(e_tr)), 1.0)

    def cox_obj(preds: np.ndarray, train_data: lgb.Dataset):
        _, g, h = _cox_breslow_grad_hess(preds, t_tr, e_tr)
        # Scale up by n_ev so LightGBM leaf regularization operates on standard magnitude
        return g * n_ev, np.maximum(h * n_ev, 1e-4)

    dtr = lgb.Dataset(X_tr, label=t_tr, free_raw_data=False)
    params = {
        "objective": cox_obj,
        "learning_rate": 0.04,
        "num_leaves": 15,
        "max_depth": 4,
        "min_child_samples": max(10, min(40, len(t_tr) // 40)),
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.8,
        "reg_lambda": 5.0,
        "seed": seed,
        "num_threads": 1,
        "verbose": -1,
    }
    bst = lgb.train(params, dtr, num_boost_round=130)
    eta_tr = bst.predict(X_tr).astype(np.float64)
    eta_ev = bst.predict(X_ev).astype(np.float64)
    h_t, h_v = breslow_baseline_fit(t_tr, e_tr, eta_tr)
    return breslow_predict_survival(h_t, h_v, eta_ev, eval_grid)


def fit_predict_catboost_cox(
    X_tr: np.ndarray, t_tr: np.ndarray, e_tr: np.ndarray, X_ev: np.ndarray, eval_grid: np.ndarray, seed: int = 42
) -> np.ndarray:
    """Native CatBoost loss_function='Cox' (positive times = event, negative times = censored) + Breslow H0(t)."""
    y_cb = np.where(e_tr == 1, t_tr, -t_tr).astype(np.float64)
    cb = CatBoostRegressor(
        loss_function="Cox",
        iterations=220,
        learning_rate=0.045,
        depth=4,
        l2_leaf_reg=6.0,
        random_seed=seed,
        thread_count=1,
        allow_writing_files=False,
        verbose=0,
    )
    cb.fit(X_tr, y_cb)
    eta_tr = cb.predict(X_tr).astype(np.float64)
    eta_ev = cb.predict(X_ev).astype(np.float64)
    h_t, h_v = breslow_baseline_fit(t_tr, e_tr, eta_tr)
    return breslow_predict_survival(h_t, h_v, eta_ev, eval_grid)


def solve_ibs_simplex_weights(
    S_oof_list: List[np.ndarray],
    t_fit: np.ndarray,
    e_fit: np.ndarray,
    eval_grid: np.ndarray,
    reg_eta: float = 1e-4,
) -> np.ndarray:
    """Strictly inside-fold convex simplex optimization minimizing exact Graf (1999) IPCW
    Integrated Brier Score (IBS) over the 20-quantile evaluation grid (ZERO test peeking!).
    """
    K = len(S_oof_list)
    n, G = S_oof_list[0].shape
    # Stack S_oof -> (K, n, G)
    S_stack = np.stack(S_oof_list, axis=0)

    # Precompute IPCW Graf Brier weights strictly on fit_loc
    g_t, g_s = km_estimator_fit(t_fit, 1 - e_fit)
    G_T = np.maximum(km_eval(g_t, g_s, t_fit), 0.05)       # (n,)
    G_grid = np.maximum(km_eval(g_t, g_s, eval_grid), 0.05)  # (G,)

    # Trapezoidal integration weights over eval_grid
    dt = np.diff(eval_grid)
    trap_w = np.zeros(G, dtype=np.float64)
    trap_w[0] = 0.5 * dt[0]
    trap_w[-1] = 0.5 * dt[-1]
    trap_w[1:-1] = 0.5 * (dt[:-1] + dt[1:])
    trap_w /= max(float(eval_grid[-1] - eval_grid[0]), 1e-8)

    # Per-(i, j) indicator and target:
    #   if T_i <= tau_j & E_i == 1: target = 0, weight = trap_w[j] / (n * G_T[i])
    #   if T_i > tau_j:             target = 1, weight = trap_w[j] / (n * G_grid[j])
    ev_mask = (t_fit[:, None] <= eval_grid[None, :]) & (e_fit[:, None] == 1)
    alive_mask = t_fit[:, None] > eval_grid[None, :]
    Y_bin = alive_mask.astype(np.float64)
    W_ij = np.where(ev_mask, trap_w[None, :] / (n * G_T[:, None]), 0.0) + np.where(
        alive_mask, trap_w[None, :] / (n * G_grid[None, :]), 0.0
    )

    u = np.ones(K, dtype=np.float64) / float(K)

    def obj_and_grad(w: np.ndarray):
        S_mix = np.tensordot(w, S_stack, axes=(0, 0))  # (n, G)
        diff = S_mix - Y_bin
        loss = float(np.sum(W_ij * (diff ** 2))) + reg_eta * float(np.sum((w - u) ** 2))
        grad = 2.0 * np.tensordot(S_stack, W_ij * diff, axes=([1, 2], [0, 1])) + 2.0 * reg_eta * (w - u)
        return loss, grad

    res = minimize(
        obj_and_grad,
        x0=u,
        jac=True,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * K,
        constraints=[{"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)}],
        options={"ftol": 1e-11, "maxiter": 300},
    )
    w_opt = np.clip(res.x if res.success else u, 0.0, 1.0)
    w_opt /= max(float(np.sum(w_opt)), 1e-12)
    return w_opt


def fit_all_survival_arms_single_fold(
    X_tr_raw: np.ndarray,
    t_tr: np.ndarray,
    e_tr: np.ndarray,
    X_te_raw: np.ndarray,
    deephit_oof: np.ndarray,
    deephit_cal: np.ndarray,
    deephit_te: np.ndarray,
    eval_grid: np.ndarray,
    f_idx: int,
) -> Dict[str, object]:
    """Fit ALL 9 survival arms strictly on outer training fold (using identical 80/20 fit_loc / cal_loc
    split as survival_deephit_gpu.py) and produce outer test survival matrices S(t | x) plus exact
    Candes, Lei & Ren (JRSS-B 2023) IPCW-weighted split-conformal 90% survival lower bounds.
    """
    # Exact identical 80/20 split-conformal partition as survival_deephit_gpu.py!
    rng_sp = np.random.default_rng(700 + f_idx)
    perm = rng_sp.permutation(len(t_tr))
    n_cal = max(30, int(0.20 * len(t_tr)))
    cal_loc = perm[:n_cal]
    fit_loc = perm[n_cal:]

    X_fit_raw, t_fit, e_fit = X_tr_raw[fit_loc], t_tr[fit_loc], e_tr[fit_loc]
    X_cal_raw, t_cal, e_cal = X_tr_raw[cal_loc], t_tr[cal_loc], e_tr[cal_loc]
    n_fit = len(t_fit)
    n_cal_eff = len(t_cal)
    G = len(eval_grid)

    # ---- Step 1: Inner 3-fold OOF strictly inside fit_loc for IPCW-IBS Simplex Stacking ----
    in_strata = make_event_time_strata(t_fit, e_fit)
    skf_in = StratifiedKFold(n_splits=3, shuffle=True, random_state=42 + f_idx)
    S_oof = {fam: np.zeros((n_fit, G), dtype=np.float64) for fam in BASE_FAMILIES}
    S_oof["DeepHit_PyTorch"] = deephit_oof.astype(np.float64)

    for k, (itr, iva) in enumerate(skf_in.split(X_fit_raw, in_strata)):
        prep_i = FoldSurvPreprocessor(n_ple_bins=8).fit(X_fit_raw[itr])
        Xit = prep_i.transform_std(X_fit_raw[itr])
        Xiv = prep_i.transform_std(X_fit_raw[iva])
        tit, eit = t_fit[itr], e_fit[itr]
        sd = 100 + f_idx * 17 + k
        S_oof["CoxPH_ElasticNet"][iva] = fit_predict_coxph_enet(Xit, tit, eit, Xiv, eval_grid)
        S_oof["RSF_ExtraTrees"][iva] = fit_predict_rsf(Xit, tit, eit, Xiv, eval_grid, seed=sd)
        S_oof["XGBoost_AFT"][iva] = fit_predict_xgboost_aft(Xit, tit, eit, Xiv, eval_grid, seed=sd)
        S_oof["LightGBM_Cox"][iva] = fit_predict_lightgbm_cox(Xit, tit, eit, Xiv, eval_grid, seed=sd)
        S_oof["CatBoost_Cox"][iva] = fit_predict_catboost_cox(Xit, tit, eit, Xiv, eval_grid, seed=sd)

    # Solve exact Graf IPCW-IBS convex simplex weights strictly on inner OOF!
    w_opt = solve_ibs_simplex_weights([S_oof[f] for f in BASE_FAMILIES], t_fit, e_fit, eval_grid)

    # ---- Step 2: Fit full fit_loc models and score BOTH cal_loc and outer test ----
    prep_f = FoldSurvPreprocessor(n_ple_bins=8).fit(X_fit_raw)
    Xf = prep_f.transform_std(X_fit_raw)
    Xc = prep_f.transform_std(X_cal_raw)
    Xe = prep_f.transform_std(X_te_raw)
    X_ce = np.vstack([Xc, Xe])

    km_t, km_s = km_estimator_fit(t_fit, e_fit)
    km_grid = km_eval(km_t, km_s, eval_grid)
    S_cal_map: Dict[str, np.ndarray] = {"Kaplan_Meier": np.tile(km_grid[None, :], (n_cal_eff, 1))}
    S_te_map: Dict[str, np.ndarray] = {"Kaplan_Meier": np.tile(km_grid[None, :], (len(Xe), 1))}

    sd_f = 500 + f_idx * 31
    for fam, fn in [
        ("CoxPH_ElasticNet", lambda: fit_predict_coxph_enet(Xf, t_fit, e_fit, X_ce, eval_grid)),
        ("RSF_ExtraTrees", lambda: fit_predict_rsf(Xf, t_fit, e_fit, X_ce, eval_grid, seed=sd_f)),
        ("XGBoost_AFT", lambda: fit_predict_xgboost_aft(Xf, t_fit, e_fit, X_ce, eval_grid, seed=sd_f)),
        ("LightGBM_Cox", lambda: fit_predict_lightgbm_cox(Xf, t_fit, e_fit, X_ce, eval_grid, seed=sd_f)),
        ("CatBoost_Cox", lambda: fit_predict_catboost_cox(Xf, t_fit, e_fit, X_ce, eval_grid, seed=sd_f)),
    ]:
        S_ce = fn()
        S_cal_map[fam] = S_ce[:n_cal_eff]
        S_te_map[fam] = S_ce[n_cal_eff:]

    S_cal_map["DeepHit_PyTorch"] = deephit_cal.astype(np.float64)
    S_te_map["DeepHit_PyTorch"] = deephit_te.astype(np.float64)

    # Equal-weight ablation vs exact IPCW-IBS Simplex BW_SURVIVAL_PRISM
    S_cal_stack = np.stack([S_cal_map[f] for f in BASE_FAMILIES], axis=0)
    S_te_stack = np.stack([S_te_map[f] for f in BASE_FAMILIES], axis=0)

    S_cal_map["Ablation_EqualSurvivalAvg"] = np.mean(S_cal_stack, axis=0)
    S_te_map["Ablation_EqualSurvivalAvg"] = np.mean(S_te_stack, axis=0)

    S_cal_prism = np.tensordot(w_opt, S_cal_stack, axes=(0, 0))
    S_te_prism = np.tensordot(w_opt, S_te_stack, axes=(0, 0))
    S_cal_map["BW_SURVIVAL_PRISM"] = np.clip(S_cal_prism, 1e-6, 1.0)
    S_te_map["BW_SURVIVAL_PRISM"] = np.clip(S_te_prism, 1e-6, 1.0)

    # ---- Step 3: Exact Candes, Lei & Ren (JRSS-B 2023) IPCW-Weighted Split-Conformal 90% LPB ----
    conf = candes_lei_ren_conformal_lpb(
        t_fit, e_fit, t_cal, e_cal,
        S_cal_map["BW_SURVIVAL_PRISM"], S_te_map["BW_SURVIVAL_PRISM"],
        eval_grid, alpha=0.10,
    )
    # Also parametric XGBoost-AFT raw 10% quantile lower bound baseline
    conf_aft = candes_lei_ren_conformal_lpb(
        t_fit, e_fit, t_cal, e_cal,
        S_cal_map["XGBoost_AFT"], S_te_map["XGBoost_AFT"],
        eval_grid, alpha=0.10,
    )
    conf["lpb_aft_parametric"] = conf_aft["lpb_raw_quantile"]

    return {
        "S_te": S_te_map,
        "simplex_weights": {f: round(float(w_opt[i]), 6) for i, f in enumerate(BASE_FAMILIES)},
        "conformal": conf,
        "t_fit": t_fit,
        "e_fit": e_fit,
    }
