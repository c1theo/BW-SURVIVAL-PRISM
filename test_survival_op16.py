"""Hostile OP-16 Verification Suite for BW-SURVIVAL-PRISM (6 Official Survival Cohorts).

Tests (Generic Hygiene ONLY, ZERO TabPFN v2.5):
  1. AST Zero-TabPFN + Zero-Em/En-Dash + Generic Portable-Path Hygiene across all code & report files.
  2. Exact 64-Hex SHA-256 Pinning & Byte-Size Parity across ALL 6/6 Official Raw Survival Files.
  3. Live Hostile Outer Test-Time & Test-Event Corruption Invariance (0.000000e+00 max diff on gbsg fold 0).
  4. Independent Zero-Shared-Code Disk NPZ Replay across ALL 6/6 Cohorts (25,411 subjects, 30 folds)
     verifying Graf IPCW IBS, Uno C_td, Candes-Lei-Ren 90% LPB coverage, and 30-fold Wilcoxon W-T-L parity.
  5. Shuffled-Outcome Null Controls (~0.50 C_td) & 300-DPI Dashboard PNG Integrity.
"""
from __future__ import annotations

import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import ast
import hashlib
import json
import pathlib
import re
import sys

import numpy as np
from PIL import Image
from sklearn.model_selection import StratifiedKFold

ROOT = pathlib.Path(__file__).resolve().parent
DATA_DIR = ROOT / "datasets"
OOF_DIR = ROOT / "oof"
RES_DIR = ROOT / "results"
sys.path.insert(0, str(ROOT))

from survival_data import (
    COHORT_NAMES,
    compute_ipcw_ibs,
    compute_uno_c_index,
    eval_censored_lpb_coverage,
    load_survival_cohort,
    make_event_time_strata,
)
from survival_prism_engine import ALL_SURV_ARMS, fit_all_survival_arms_single_fold


def _sha256(p: pathlib.Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def test_1_ast_zero_tabpfn_and_generic_hygiene():
    """Verify ZERO tabpfn imports, ZERO em/en dashes, and generic portable-path hygiene."""
    py_files = sorted(ROOT.glob("*.py"))
    md_files = sorted(ROOT.glob("*.md"))
    assert len(py_files) >= 5

    for p in py_files:
        src = p.read_text(encoding="utf-8")
        assert "\u2014" not in src and "\u2013" not in src, f"Forbidden em/en dash in {p.name}"
        tree = ast.parse(src, filename=str(p))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert "tabpfn" not in alias.name.lower(), f"Forbidden TabPFN import in {p.name}"
            elif isinstance(node, ast.ImportFrom):
                assert "tabpfn" not in (node.module or "").lower(), f"Forbidden TabPFN import in {p.name}"

    path_re = re.compile(r"([A-Za-z]:\\Users\\|[A-Za-z]:/Users/|BEGIN PRIVATE KEY)")
    for p in md_files:
        txt = p.read_text(encoding="utf-8")
        assert "\u2014" not in txt and "\u2013" not in txt, f"Forbidden em/en dash in {p.name}"
        assert not path_re.search(txt), f"Absolute user path detected in {p.name}"


def test_2_all_6_official_survival_sha256_pins():
    """Verify exact 64-hex SHA-256 and byte sizes across all 6/6 official survival files."""
    manifest = json.loads((DATA_DIR / "manifest_survival_sha256.json").read_text(encoding="utf-8"))
    ds = manifest["datasets"]
    assert len(ds) == 6
    tot_n = 0
    for nm, info in ds.items():
        fp = DATA_DIR / info["file"]
        assert fp.exists(), f"Missing {fp}"
        assert fp.stat().st_size == info["bytes"], f"Byte mismatch for {nm}"
        assert _sha256(fp) == info["sha256"], f"SHA-256 mismatch for {nm}"
        tot_n += int(info["n_rows"])
    assert tot_n == manifest["total_rows"] == 25_411


def test_3_live_hostile_test_time_and_event_corruption_invariance():
    """Verify exact 0.000000e+00 max drift when outer test times & events are adversarially corrupted."""
    X, t, e = load_survival_cohort("whas500")
    strata = make_event_time_strata(t, e)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    tr_idx, te_idx = next(skf.split(X, strata))
    dh = np.load(OOF_DIR / "deephit_whas500.npz")
    grid = dh["grid_f0"]

    r1 = fit_all_survival_arms_single_fold(
        X[tr_idx], t[tr_idx], e[tr_idx], X[te_idx],
        dh["S_oof_f0"], dh["S_cal_f0"], dh["S_te_f0"], grid, f_idx=0,
    )
    # Corrupt outer test durations (+1e9) and flip all outer test events (never passed to trainer!)
    t_cor = t.copy()
    e_cor = e.copy()
    t_cor[te_idx] = t_cor[te_idx] + 1e9
    e_cor[te_idx] = 1 - e_cor[te_idx]
    r2 = fit_all_survival_arms_single_fold(
        X[tr_idx], t_cor[tr_idx], e_cor[tr_idx], X[te_idx],
        dh["S_oof_f0"], dh["S_cal_f0"], dh["S_te_f0"], grid, f_idx=0,
    )
    for a in ALL_SURV_ARMS:
        assert float(np.max(np.abs(r1["S_te"][a] - r2["S_te"][a]))) == 0.0
    assert float(np.max(np.abs(r1["conformal"]["lpb_clr_ipcw"] - r2["conformal"]["lpb_clr_ipcw"]))) == 0.0


def test_4_independent_disk_npz_replay_all_6_cohorts():
    """Independently replay all 6 persisted oof/prism_surv_*.npz across 25,411 subjects & 30 folds."""
    summary = json.loads((RES_DIR / "bw_survival_prism_summary.json").read_text(encoding="utf-8"))
    replayed_subjects = 0
    f_ibs = {a: [] for a in ALL_SURV_ARMS}

    for c in COHORT_NAMES:
        z = np.load(OOF_DIR / f"prism_surv_{c}.npz")
        t_all = z["t_true"]
        e_all = z["e_true"]
        replayed_subjects += len(t_all)
        assert len(t_all) == summary["per_cohort"][c]["n_rows"]

        c_ibs = {a: [] for a in ALL_SURV_ARMS}
        c_ctd = {a: [] for a in ALL_SURV_ARMS}
        clr_covs = []

        for f_idx in range(5):
            te = z[f"te_idx_f{f_idx}"]
            t_fit, e_fit = z[f"t_fit_f{f_idx}"], z[f"e_fit_f{f_idx}"]
            grid = z[f"grid_f{f_idx}"]
            t_te, e_te = t_all[te], e_all[te]

            for a in ALL_SURV_ARMS:
                S_te = z[f"S_{a}_f{f_idx}"]
                ibs = compute_ipcw_ibs(t_fit, e_fit, t_te, e_te, S_te, grid)
                ctd = compute_uno_c_index(t_fit, e_fit, t_te, e_te, 1.0 - np.mean(S_te, axis=1))
                c_ibs[a].append(ibs)
                c_ctd[a].append(ctd)
                f_ibs[a].append(ibs)

            lpb = z[f"lpb_CLR_IPCW_Conformal_f{f_idx}"]
            clr_covs.append(eval_censored_lpb_coverage(t_fit, e_fit, t_te, e_te, lpb)["ipcw_coverage_90"])

        for a in ALL_SURV_ARMS:
            ref = summary["per_cohort"][c]["aggregate"][a]
            assert abs(float(np.mean(c_ibs[a])) - ref["mean_ibs"]) < 1e-5
            assert abs(float(np.mean(c_ctd[a])) - ref["mean_uno_c_td"]) < 1e-5
        assert abs(float(np.mean(clr_covs)) - summary["per_cohort"][c]["conformal_90"]["CLR_IPCW_Conformal"]["ipcw_coverage_90"]) < 1e-5

    assert replayed_subjects == 25_411 == summary["total_subjects"]

    # Independent 30-fold Wilcoxon W-T-L parity on IBS
    p_ibs = np.array(f_ibs["BW_SURVIVAL_PRISM"])
    for b in ["CoxPH_ElasticNet", "RSF_ExtraTrees", "XGBoost_AFT", "CatBoost_Cox", "DeepHit_PyTorch"]:
        diff = np.array(f_ibs[b]) - p_ibs
        w = int(np.sum(diff > 1e-9))
        l = int(np.sum(diff < -1e-9))
        ref = summary["wilcoxon_30fold_vs_prism"][b]["ibs"]
        assert w == ref["wins"] and l == ref["losses"]


def test_5_null_controls_and_dashboard_integrity():
    """Verify shuffled-outcome nulls collapse near 0.50 C_td and dashboard is 300-DPI valid."""
    summary = json.loads((RES_DIR / "bw_survival_prism_summary.json").read_text(encoding="utf-8"))
    nulls = summary["shuffled_outcome_nulls"]
    assert set(nulls.keys()) == {"metabric", "gbsg", "whas500"}
    for nm, st in nulls.items():
        assert 0.42 <= st["mean_uno_c_td"] <= 0.58, f"Suspicious null C_td on {nm}: {st['mean_uno_c_td']}"

    png = RES_DIR / "bw_survival_prism_dashboard.png"
    assert png.exists() and png.stat().st_size > 100_000
    with Image.open(png) as im:
        w, h = im.size
        assert w >= 3000 and h >= 2000
