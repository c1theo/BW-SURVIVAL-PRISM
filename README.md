# BW-SURVIVAL-PRISM

**Multi-Family IPCW-IBS Simplex Stacking & Candes-Lei-Ren (*JRSS-B* 2023) Conformal Survival Lower Bounds Across Six Official Right-Censored Clinical Cohorts (`25,411` Subjects, `11,361` Events, `30` Event-Stratified Folds, 100% Commercial-Permissive / Zero `TabPFN v2.5`)**

- **Organization:** [BespokeWorks AI Ltd](https://bespokeworks.ai) (Author: Theo Coleman)
- **Preprint (CC-BY-4.0):** [`BW_SURVIVAL_PRISM_PREPRINT.pdf`](BW_SURVIVAL_PRISM_PREPRINT.pdf)
- **Full Technical Report:** [`BW_SURVIVAL_PRISM_REPORT.md`](BW_SURVIVAL_PRISM_REPORT.md)
- **Verified Summary JSON:** [`results/bw_survival_prism_summary.json`](results/bw_survival_prism_summary.json)

## Verified Headline Results (`25,411` Subjects, `30` Folds, `6/6` Official Cohorts)

- **Official SHA-256 Pinned Cohorts:** `SUPPORT` (`8,873`), `METABRIC` (`1,904`), `GBSG` (`2,232`), `FLCHAIN` (`7,874`, leaky post-death `chapter` dropped), `WHAS500` (`500`), `NWTCO` (`4,028`, leaky case-cohort `in.subcohort` dropped) spanning `32.0%` to `85.8%` right-censoring (`datasets/manifest_survival_sha256.json`).
- **Macro Graf IPCW Integrated Brier Score (`IBS`, Lower is Better):** **`BW_SURVIVAL_PRISM` ranks UNANIMOUS `#1` of `9`** (**`0.1437`**, Friedman 30-fold Avg Rank **`1.83`**, `chi2 = 93.66, p = 2.19e-17`), **sweeping ALL `8/8` competitors on 30-fold paired two-sided Wilcoxon (`p <= 1.46e-03`)** (`Ablation_EqualSurvivalAvg 0.1449 24W-6L p=5.05e-04`, `LightGBM_Cox 0.1464`, `RSF_ExtraTrees 0.1464`, `XGBoost_AFT 0.1474`, `CoxPH_ElasticNet 0.1476`, `CatBoost_Cox 0.1517`, `DeepHit_PyTorch 0.1581`, `Kaplan_Meier 0.1690`) and beating the strongest single survival family on `5/6` cohorts (honestly disclosing small `WHAS500` `N=500` IBS `0.1555 vs 0.1517`).
- **Macro Uno IPCW `C_td` & `iAUC` (Higher is Better):** **`BW_SURVIVAL_PRISM` = `0.7055` Uno `C_td` (`#2` of `9`, Friedman Rk `2.90, p = 5.23e-09`)** and **`0.7451` Macro `iAUC`**, beating ALL `6/6` single survival families (honestly disclosing statistical tie vs `Ablation_EqualSurvivalAvg 0.7059 p=0.529` NS and non-significant lead vs `DeepHit_PyTorch 0.6958 p=0.0636` NS).
- **Exact Candes, Lei & Ren (*JRSS-B* 2023) IPCW-Weighted Split-Conformal `90%` Survival Lower Bounds:** **`92.59%`** Macro IPCW test coverage (`89.21%` to `95.85%` across all `6` cohorts) vs Unweighted Conformal (`91.96%`), Raw PRISM 10% (`78.65%`), and Parametric `XGBoost_AFT` 10% (`76.81%`, collapsing to `52.07%` on `85.8%`-censored `NWTCO`).

![BW-SURVIVAL-PRISM 4-Panel Dashboard](results/bw_survival_prism_dashboard.png)

## Reproducing & Auditing

```bash
python fetch_survival_datasets.py      # Download & SHA-256 verify all 6 official cohorts
python -m pytest -v test_survival_op16.py  # Runs AST zero-TabPFN, live +1e9 corruption invariance, 30-fold NPZ replay
```
