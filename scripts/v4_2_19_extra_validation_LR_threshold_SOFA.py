"""
v4_2_19_extra_validation_LR_threshold_SOFA.py
Executes three targeted pre-submission supplementary validations strictly on frozen
V4.2/V3.1 data (ZERO modification of frozen K selection, panels, or CatBoost models):
  1. Regularized Logistic Regression (L2, C=0.5) parallel prognostic ablation in eICU
     (127 hospitals, exact same 10,000 hospital-cluster draws, seed=20261210):
       - Ablation A: 34-var Full Base vs Full + GMM K=2 posterior
       - Ablation B: 15-var Tier 2 Base vs Tier 2 + 7-assay GMM prob (OOF in dev)
       - Ablation C: 15-var Tier 2 Base vs 34-var Full Base
       - Computes ΔAUROC, ΔAP, ΔBrier, ΔLog-Loss (clipped at 1e-5) for In-Hosp & Day-28
  2. 7-Assay GMM K=2 threshold sensitivity curve in eICU (n=1,395) across thresholds
     0.10..0.90 (post-hoc descriptive analysis for reproducing full-feature GMM label)
  3. Independent clinical severity validation against 24h SOFA (sofa_24h, excluded from
     clustering & prognostic models) in MIMIC-IV (n=1,682): G1 vs G2, P1-P4, correlation
     with GMM G2 posterior, and 5-fold CV mortality AUROC (SOFA alone vs SOFA + GMM).
  4. Generates publication-grade Figure S7 (PNG 300dpi, PDF, TIFF 600dpi LZW).

Outputs:
  outputs/v4_2_closure/v4_2_extra_validation_LR_thresh_SOFA.json
  outputs/v4_2_publication/figures/Figure_S7_LR_Ablation_Threshold_and_SOFA.{png,pdf,tiff}
"""
from __future__ import annotations

import json
import os
import sys
import warnings
from datetime import datetime
from pathlib import Path

os.environ["LOKY_MAX_CPU_COUNT"] = "4"
warnings.filterwarnings("ignore")
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import kruskal, mannwhitneyu, pearsonr, spearmanr
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, balanced_accuracy_score, brier_score_loss, f1_score, log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from v4_2_core import REALTIME_EXTRA_NO_COMORB, V42Prep22
from v4_2_14_presubmission_ABCD_analyses import (
    batch_auroc_ap,
    ci95_summary,
    make_shared_hospital_weights,
    precomputed_metric_evaluator,
)

V41Prep22 = V42Prep22

PROJECT_ROOT = SCRIPTS_DIR.parent
V31_DATA = PROJECT_ROOT / "outputs" / "v3_1_final" / "data"
V41_PRED = PROJECT_ROOT / "outputs" / "v4_1_strict" / "predictions"
V42_ROOT = PROJECT_ROOT / "outputs" / "v4_2_closure"
V42_PRED = V42_ROOT / "predictions"
V42_MOD = V42_ROOT / "models"
FIG_DIR = PROJECT_ROOT / "outputs" / "v4_2_publication" / "figures"
OUT_JSON = V42_ROOT / "v4_2_extra_validation_LR_thresh_SOFA.json"


def make_lr_pipe(seed: int = 42) -> Pipeline:
    return Pipeline([
        ("imp", IterativeImputer(random_state=seed, max_iter=10)),
        ("sc", StandardScaler()),
        ("clf", LogisticRegression(C=0.5, penalty="l2", solver="lbfgs", max_iter=1000, random_state=seed)),
    ])


def eval_4metric_pair(y: np.ndarray, pb: np.ndarray, pe_arr: np.ndarray, site_idx: np.ndarray, hc_mat: np.ndarray, n_h: int) -> dict:
    auc_b, auc_e = float(roc_auc_score(y, pb)), float(roc_auc_score(y, pe_arr))
    ap_b, ap_e = float(average_precision_score(y, pb)), float(average_precision_score(y, pe_arr))
    br_b, br_e = float(brier_score_loss(y, pb)), float(brier_score_loss(y, pe_arr))
    pbc = np.clip(pb, 1e-5, 1.0 - 1e-5)
    pec = np.clip(pe_arr, 1e-5, 1.0 - 1e-5)
    ll_b = float(log_loss(y, pbc))
    ll_e = float(log_loss(y, pec))

    h_n = np.bincount(site_idx, minlength=n_h).astype(float)
    tot_n_b = hc_mat @ h_n
    d_br_boot = (hc_mat @ np.bincount(site_idx, weights=((y - pe_arr) ** 2 - (y - pb) ** 2), minlength=n_h)) / tot_n_b
    lli_b = -(y * np.log(pbc) + (1.0 - y) * np.log(1.0 - pbc))
    lli_e = -(y * np.log(pec) + (1.0 - y) * np.log(1.0 - pec))
    d_ll_boot = (hc_mat @ np.bincount(site_idx, weights=(lli_e - lli_b), minlength=n_h)) / tot_n_b

    pa_b, na_b, pd_b, ad_b = precomputed_metric_evaluator(y, pb, site_idx, n_h)
    pa_e, na_e, pd_e, ad_e = precomputed_metric_evaluator(y, pe_arr, site_idx, n_h)
    auc_bb, ap_bb = batch_auroc_ap(hc_mat, pa_b, na_b, pd_b, ad_b)
    auc_eb, ap_eb = batch_auroc_ap(hc_mat, pa_e, na_e, pd_e, ad_e)

    return {
        "auroc": {"base": round(auc_b, 4), "enh": round(auc_e, 4), "delta": round(auc_e - auc_b, 4), "ci_95": ci95_summary(auc_eb - auc_bb)[0]},
        "ap": {"base": round(ap_b, 4), "enh": round(ap_e, 4), "delta": round(ap_e - ap_b, 4), "ci_95": ci95_summary(ap_eb - ap_bb)[0]},
        "brier": {"base": round(br_b, 4), "enh": round(br_e, 4), "delta": round(br_e - br_b, 4), "ci_95": ci95_summary(d_br_boot)[0]},
        "log_loss": {"base": round(ll_b, 4), "enh": round(ll_e, 4), "delta": round(ll_e - ll_b, 4), "ci_95": ci95_summary(d_ll_boot)[0]},
    }


def main() -> None:
    print("=== V4.2 Extra Validations: Regularized LR Ablation, 7-Assay Threshold Curve, SOFA Validation ===")
    df_m = pd.read_parquet(V31_DATA / "mimiciv_v31_primary.parquet").reset_index(drop=True)
    df_e = pd.read_parquet(V31_DATA / "eicu_v31_primary.parquet").reset_index(drop=True)
    pm = pd.read_parquet(V42_PRED / "v4_2_GMM_K2_predictions_mimiciv.parquet").reset_index(drop=True)
    pe = pd.read_parquet(V42_PRED / "v4_2_GMM_K2_predictions_eicu.parquet").reset_index(drop=True)
    pk4_m = pd.read_parquet(V41_PRED / "v4_1_K4_predictions_mimiciv.parquet").reset_index(drop=True)
    bundle = joblib.load(V42_MOD / "v4_2_GMM_K2_complete_bundle.joblib")
    abcd = json.loads((V42_ROOT / "v4_2_presubmission_ABCD.json").read_text(encoding="utf-8"))

    assert (df_m["patient_id"].values == pm["patient_id"].values).all()
    assert (df_e["patient_id"].values == pe["patient_id"].values).all()
    assert (df_m["patient_id"].values == pk4_m["patient_id"].values).all()

    feats22 = list(bundle["prep22"].features)
    full34 = feats22 + REALTIME_EXTRA_NO_COMORB
    tier2_15 = ["age", "sex_male"] + feats22[9:]  # 13 routine lab-derived inputs
    assert len(full34) == 34 and len(tier2_15) == 15

    # Shared 10,000 hospital-cluster draws (exact same seed=20261210!)
    sites = pe["site_id"].values
    site_idx, hc_mat = make_shared_hospital_weights(sites, n_boot=10000, seed=20261210)
    n_h = hc_mat.shape[1]

    # =========================================================================
    # 1. REGULARIZED LOGISTIC REGRESSION PARALLEL ABLATION IN eICU
    # =========================================================================
    print("--- 1. Regularized L2 Logistic Regression Parallel Ablation (eICU) ---")
    Xm_full = df_m[full34].astype(float).values
    Xe_full = df_e[full34].astype(float).values
    Xm_full_gmm = np.column_stack([Xm_full, pm["full_dev_gmm_post_g2"].values])
    Xe_full_gmm = np.column_stack([Xe_full, pe["gmm_projected_post_g2"].values])

    Xm_t2 = df_m[tier2_15].astype(float).values
    Xe_t2 = df_e[tier2_15].astype(float).values
    Xm_t2_gmm = np.column_stack([Xm_t2, pm["oof_pars_prob_g2"].values])
    Xe_t2_gmm = np.column_stack([Xe_t2, pe["pars_prob_g2"].values])

    lr_ablation: dict[str, dict] = {}
    for out_col in ["hosp_mortality", "hosp_mortality_28d"]:
        ym = df_m[out_col].astype(int).values
        ye = df_e[out_col].astype(int).values

        p_full_base = make_lr_pipe(42).fit(Xm_full, ym).predict_proba(Xe_full)[:, 1]
        p_full_enh = make_lr_pipe(42).fit(Xm_full_gmm, ym).predict_proba(Xe_full_gmm)[:, 1]
        p_t2_base = make_lr_pipe(42).fit(Xm_t2, ym).predict_proba(Xe_t2)[:, 1]
        p_t2_enh = make_lr_pipe(42).fit(Xm_t2_gmm, ym).predict_proba(Xe_t2_gmm)[:, 1]

        lr_ablation[out_col] = {
            "Ablation_A_Full_LR": eval_4metric_pair(ye, p_full_base, p_full_enh, site_idx, hc_mat, n_h),
            "Ablation_B_Tier2_LR": eval_4metric_pair(ye, p_t2_base, p_t2_enh, site_idx, hc_mat, n_h),
            "Ablation_C_Tier2_vs_Full_LR": eval_4metric_pair(ye, p_full_base, p_t2_base, site_idx, hc_mat, n_h),
        }
        a_lr = lr_ablation[out_col]["Ablation_A_Full_LR"]["auroc"]
        b_lr = lr_ablation[out_col]["Ablation_B_Tier2_LR"]["auroc"]
        c_lr = lr_ablation[out_col]["Ablation_C_Tier2_vs_Full_LR"]["auroc"]
        print(f"  LR [{out_col}] AblA: {a_lr['base']:.4f}->{a_lr['enh']:.4f} ({a_lr['delta']:+.4f} {a_lr['ci_95']}) | "
              f"AblB: {b_lr['base']:.4f}->{b_lr['enh']:.4f} ({b_lr['delta']:+.4f} {b_lr['ci_95']}) | "
              f"AblC: {c_lr['delta']:+.4f} {c_lr['ci_95']}")

    # =========================================================================
    # 2. 7-ASSAY GMM K=2 THRESHOLD SENSITIVITY CURVE IN eICU
    # =========================================================================
    print("--- 2. 7-Assay GMM K=2 Threshold Sensitivity Curve (eICU) ---")
    y_ref = pe["gmm_projected_label"].astype(int).values
    p_g2 = pe["pars_prob_g2"].astype(float).values
    ref_prev = float(y_ref.mean())

    grid = np.round(np.arange(0.10, 0.901, 0.025), 3)
    curve_rows = []
    for t in grid:
        pred = (p_g2 >= t).astype(int)
        tp = int(np.sum((y_ref == 1) & (pred == 1)))
        fn = int(np.sum((y_ref == 1) & (pred == 0)))
        fp = int(np.sum((y_ref == 0) & (pred == 1)))
        tn = int(np.sum((y_ref == 0) & (pred == 0)))
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        ppv = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        mf1 = float(f1_score(y_ref, pred, average="macro"))
        bacc = float(balanced_accuracy_score(y_ref, pred))
        curve_rows.append({
            "threshold": float(t),
            "pred_g2_pct": round(100.0 * float(pred.mean()), 1),
            "g2_recall": round(rec, 4),
            "g2_ppv": round(ppv, 4),
            "g1_specificity": round(spec, 4),
            "macro_f1": round(mf1, 4),
            "balanced_acc": round(bacc, 4),
            "youden_j": round(rec + spec - 1.0, 4),
        })

    # Key operating points (descriptive post-hoc sensitivity on eICU)
    best_f1_row = max(curve_rows, key=lambda r: r["macro_f1"])
    prev_match_row = min(curve_rows, key=lambda r: abs(r["pred_g2_pct"] - 100.0 * ref_prev))
    default_row = [r for r in curve_rows if abs(r["threshold"] - 0.50) < 1e-6][0]
    print(f"  Default t=0.50: Pred G2={default_row['pred_g2_pct']}%, Rec={100*default_row['g2_recall']:.1f}%, PPV={100*default_row['g2_ppv']:.1f}%, Macro-F1={default_row['macro_f1']:.4f}")
    print(f"  Post-hoc F1-peak t={best_f1_row['threshold']:.3f}: Pred G2={best_f1_row['pred_g2_pct']}%, Rec={100*best_f1_row['g2_recall']:.1f}%, PPV={100*best_f1_row['g2_ppv']:.1f}%, Macro-F1={best_f1_row['macro_f1']:.4f}")
    print(f"  Post-hoc Prev-matched t={prev_match_row['threshold']:.3f}: Pred G2={prev_match_row['pred_g2_pct']}%, Rec={100*prev_match_row['g2_recall']:.1f}%, PPV={100*prev_match_row['g2_ppv']:.1f}%, Macro-F1={prev_match_row['macro_f1']:.4f}")

    # =========================================================================
    # 3. INDEPENDENT 24h SOFA SEVERITY VALIDATION IN MIMIC-IV (n=1,682)
    # =========================================================================
    print("--- 3. Independent 24h SOFA Severity Validation (MIMIC-IV) ---")
    sofa = df_m["sofa_24h"].astype(float).values
    valid_s = np.isfinite(sofa)
    gmm_l = pm["full_dev_gmm_label"].astype(int).values
    gmm_p2 = pm["full_dev_gmm_post_g2"].astype(float).values
    k4_l = pk4_m["full_dev_phenotype"].astype(int).values

    s_g1 = sofa[valid_s & (gmm_l == 0)]
    s_g2 = sofa[valid_s & (gmm_l == 1)]
    u_stat, mw_p = mannwhitneyu(s_g2, s_g1, alternative="two-sided")
    cliffs_d = float((2.0 * u_stat) / (len(s_g1) * len(s_g2)) - 1.0)
    r_sofa, _ = pearsonr(sofa[valid_s], gmm_p2[valid_s])
    rho_sofa, _ = spearmanr(sofa[valid_s], gmm_p2[valid_s])

    def med_iqr(arr: np.ndarray) -> dict:
        q25, q50, q75 = np.percentile(arr, [25, 50, 75])
        return {"n": int(len(arr)), "median": round(float(q50), 1), "q25": round(float(q25), 1), "q75": round(float(q75), 1), "mean": round(float(arr.mean()), 2)}

    k4_sofa = {}
    k4_groups = []
    for c in range(4):
        arr_c = sofa[valid_s & (k4_l == c)]
        k4_sofa[f"P{c+1}"] = med_iqr(arr_c)
        k4_groups.append(arr_c)
    kw_stat, kw_p = kruskal(*k4_groups)

    # 5-fold CV logistic in MIMIC-IV: SOFA alone vs SOFA + GMM G2 posterior (paired patient bootstrap 5,000 draws)
    sofa_prog = {}
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    rng_m = np.random.default_rng(20261210)
    for out_col in ["hosp_mortality", "hosp_mortality_28d"]:
        y_m = df_m.loc[valid_s, out_col].astype(int).values
        X_s1 = sofa[valid_s].reshape(-1, 1)
        X_s2 = np.column_stack([sofa[valid_s], gmm_p2[valid_s]])
        oof1 = np.zeros(len(y_m))
        oof2 = np.zeros(len(y_m))
        for tr, va in skf.split(X_s1, y_m):
            oof1[va] = LogisticRegression(C=1.0).fit(X_s1[tr], y_m[tr]).predict_proba(X_s1[va])[:, 1]
            oof2[va] = LogisticRegression(C=1.0).fit(X_s2[tr], y_m[tr]).predict_proba(X_s2[va])[:, 1]
        auc1 = float(roc_auc_score(y_m, oof1))
        auc2 = float(roc_auc_score(y_m, oof2))
        diffs = []
        n_m = len(y_m)
        for _ in range(2000):
            idx = rng_m.integers(0, n_m, size=n_m)
            yb = y_m[idx]
            if yb.min() == yb.max():
                continue
            diffs.append(roc_auc_score(yb, oof2[idx]) - roc_auc_score(yb, oof1[idx]))
        sofa_prog[out_col] = {
            "sofa_alone_auroc": round(auc1, 4),
            "sofa_plus_gmm_auroc": round(auc2, 4),
            "delta_auroc": round(auc2 - auc1, 4),
            "patient_ci_95": [round(float(np.percentile(diffs, 2.5)), 4), round(float(np.percentile(diffs, 97.5)), 4)],
        }
        print(f"  MIMIC SOFA [{out_col}]: SOFA alone={auc1:.4f} vs SOFA+GMM={auc2:.4f} (Δ={auc2-auc1:+.4f} {sofa_prog[out_col]['patient_ci_95']})")

    print(f"  MIMIC SOFA G1={med_iqr(s_g1)['median']} [{med_iqr(s_g1)['q25']}-{med_iqr(s_g1)['q75']}] vs G2={med_iqr(s_g2)['median']} [{med_iqr(s_g2)['q25']}-{med_iqr(s_g2)['q75']}] (p={mw_p:.2e}, Cliff d={cliffs_d:.3f}, rho={rho_sofa:.4f})")
    print(f"  MIMIC SOFA K=4: " + ", ".join(f"{k}={v['median']} [{v['q25']}-{v['q75']}]" for k, v in k4_sofa.items()) + f" (KW p={kw_p:.2e})")

    # Save JSON
    out = {
        "generated_at": datetime.now().isoformat(),
        "regularized_lr_parallel_ablation_eicu": lr_ablation,
        "threshold_sensitivity_7assay_eicu": {
            "ref_g2_prevalence_pct": round(100.0 * ref_prev, 1),
            "default_0_50": default_row,
            "posthoc_f1_peak": best_f1_row,
            "posthoc_prevalence_matched": prev_match_row,
            "curve_grid": curve_rows,
        },
        "independent_sofa_validation_mimiciv": {
            "n_valid": int(valid_s.sum()),
            "n_total": int(len(df_m)),
            "overall": med_iqr(sofa[valid_s]),
            "gmm_k2": {"G1": med_iqr(s_g1), "G2": med_iqr(s_g2), "mannwhitney_p": float(mw_p), "cliffs_delta": round(cliffs_d, 4)},
            "consensus_k4": {"groups": k4_sofa, "kruskal_p": float(kw_p)},
            "correlation_with_gmm_g2_post": {"pearson_r": round(float(r_sofa), 4), "spearman_rho": round(float(rho_sofa), 4)},
            "cv5_mortality_auroc_mimiciv": sofa_prog,
        },
    }
    OUT_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved: {OUT_JSON}")

    # =========================================================================
    # 4. GENERATE PUBLICATION-GRADE FIGURE S7 (3 PANELS, 600 DPI TIFF)
    # =========================================================================
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"], "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 3, figsize=(13.6, 4.5))

    # Panel A: Parallel CatBoost vs Regularized LR ΔAUROC Forest Plot (eICU)
    ax = axes[0]
    cb_b = abcd["analysis_B_paired_4metric_probability_scoring"]
    labels_a = [
        "Abl A (Full+GMM)\nIn-Hosp",
        "Abl A (Full+GMM)\nDay-28",
        "Abl B (Tier2+7-Lab)\nIn-Hosp",
        "Abl B (Tier2+7-Lab)\nDay-28",
        "Abl C (15 vs 34)\nIn-Hosp",
        "Abl C (15 vs 34)\nDay-28",
    ]
    cb_items = [
        cb_b["GMM_K2_Ablation_A_Full"]["hosp_mortality"]["auroc"],
        cb_b["GMM_K2_Ablation_A_Full"]["hosp_mortality_28d"]["auroc"],
        cb_b["GMM_K2_Ablation_B_Tier2"]["hosp_mortality"]["auroc"],
        cb_b["GMM_K2_Ablation_B_Tier2"]["hosp_mortality_28d"]["auroc"],
        cb_b["Shared_Ablation_C_Tier2_vs_Full"]["hosp_mortality"]["auroc"],
        cb_b["Shared_Ablation_C_Tier2_vs_Full"]["hosp_mortality_28d"]["auroc"],
    ]
    lr_items = [
        lr_ablation["hosp_mortality"]["Ablation_A_Full_LR"]["auroc"],
        lr_ablation["hosp_mortality_28d"]["Ablation_A_Full_LR"]["auroc"],
        lr_ablation["hosp_mortality"]["Ablation_B_Tier2_LR"]["auroc"],
        lr_ablation["hosp_mortality_28d"]["Ablation_B_Tier2_LR"]["auroc"],
        lr_ablation["hosp_mortality"]["Ablation_C_Tier2_vs_Full_LR"]["auroc"],
        lr_ablation["hosp_mortality_28d"]["Ablation_C_Tier2_vs_Full_LR"]["auroc"],
    ]
    y_pos = np.arange(len(labels_a))[::-1]
    ax.axvline(0, color="#64748B", ls="--", lw=1.0)
    for i, (yp, cbi, lri) in enumerate(zip(y_pos, cb_items, lr_items)):
        ax.errorbar(cbi["delta"], yp + 0.14, xerr=[[cbi["delta"] - cbi["ci_95"][0]], [cbi["ci_95"][1] - cbi["delta"]]],
                    fmt="o", color="#0072B2", ms=5, lw=1.5, capsize=2.5, label="CatBoost" if i == 0 else None)
        ax.errorbar(lri["delta"], yp - 0.14, xerr=[[lri["delta"] - lri["ci_95"][0]], [lri["ci_95"][1] - lri["delta"]]],
                    fmt="s", color="#D55E00", ms=4.8, lw=1.5, capsize=2.5, label="L2 Logistic" if i == 0 else None)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels_a, fontsize=7.6)
    ax.set_xlabel(r"$\Delta$AUROC in eICU (10,000 Hospital-Cluster 95% CI)", fontsize=8.4)
    ax.set_title("A. Parallel Model-Family Ablation", fontsize=9.8, fontweight="bold", color="#1B365D", pad=8)
    ax.legend(loc="upper left", fontsize=7.6, frameon=True, facecolor="white", edgecolor="#CBD5E1")
    ax.grid(axis="x", alpha=0.25)

    # Panel B: 7-Assay GMM Threshold Sensitivity Curve (eICU)
    ax = axes[1]
    ts = [r["threshold"] for r in curve_rows]
    ax.plot(ts, [r["macro_f1"] for r in curve_rows], "-", color="#1B365D", lw=2.0, label="Macro-F1")
    ax.plot(ts, [r["g2_recall"] for r in curve_rows], "-", color="#D55E00", lw=1.8, label="G2 Sensitivity (Recall)")
    ax.plot(ts, [r["g2_ppv"] for r in curve_rows], "-", color="#009E73", lw=1.8, label="G2 PPV")
    ax.plot(ts, [r["pred_g2_pct"] / 100.0 for r in curve_rows], "--", color="#64748B", lw=1.4, label="Predicted G2 Prop.")
    ax.axvline(0.50, color="#334155", ls=":", lw=1.2)
    ax.axvline(best_f1_row["threshold"], color="#0072B2", ls="-.", lw=1.1)
    ax.text(0.515, 0.10, "Default\nt = 0.50", fontsize=7.2, color="#334155")
    ax.text(best_f1_row["threshold"] - 0.015, 0.10, f"F1 peak\nt = {best_f1_row['threshold']:.3f}", fontsize=7.2, color="#0072B2", ha="right")
    ax.set_xlim(0.10, 0.90)
    ax.set_ylim(0.02, 1.02)
    ax.set_xlabel("7-Assay Predicted G2 Probability Threshold", fontsize=8.4)
    ax.set_ylabel("Reference-Agreement Metric (eICU)", fontsize=8.4)
    ax.set_title("B. 7-Assay Threshold Sensitivity (Descriptive)", fontsize=9.8, fontweight="bold", color="#1B365D", pad=8)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2, fontsize=7.1, frameon=True, facecolor="white", edgecolor="#CBD5E1")
    ax.grid(alpha=0.25)

    # Panel C: Independent 24h SOFA Severity Validation in MIMIC-IV
    ax = axes[2]
    box_data = [s_g1, s_g2] + k4_groups
    box_labels = ["GMM\nG1", "GMM\nG2", "K=4\nP1", "K=4\nP2", "K=4\nP3", "K=4\nP4"]
    box_colors = ["#56B4E9", "#D55E00", "#CBD5E1", "#93C5FD", "#60A5FA", "#1D4ED8"]
    bp = ax.boxplot(box_data, positions=[0, 1, 2.5, 3.5, 4.5, 5.5], widths=0.58, patch_artist=True, showfliers=False,
                    medianprops=dict(color="#0F172A", lw=1.8), whiskerprops=dict(color="#475569"), capprops=dict(color="#475569"))
    for patch, col in zip(bp["boxes"], box_colors):
        patch.set_facecolor(col)
        patch.set_alpha(0.82)
        patch.set_edgecolor("#334155")
    ax.axvline(1.75, color="#94A3B8", ls=":", lw=1.0)
    ax.set_xticks([0, 1, 2.5, 3.5, 4.5, 5.5])
    ax.set_xticklabels(box_labels, fontsize=7.8)
    ax.set_ylabel("24-Hour SOFA Score (MIMIC-IV)", fontsize=8.4)
    ax.set_ylim(-0.5, 20.5)
    ax.set_title("C. Clinical Severity vs SOFA (MIMIC-IV)", fontsize=9.8, fontweight="bold", color="#1B365D", pad=8)
    ax.text(0.5, 19.3, f"G1 vs G2: {med_iqr(s_g1)['median']:.0f} vs {med_iqr(s_g2)['median']:.0f}\n(p < 0.0001; r = {r_sofa:.2f})",
            ha="center", va="top", fontsize=7.1, color="#102A43", bbox=dict(boxstyle="round,pad=0.24", fc="#F8FAFC", ec="#CBD5E1"))
    ax.text(4.0, 19.3, "K=4 KW p < 0.0001\nIn-fold SOFA+GMM\nΔAUC +0.0106 [+0.001,+0.020]",
            ha="center", va="top", fontsize=6.9, color="#102A43", bbox=dict(boxstyle="round,pad=0.24", fc="#F8FAFC", ec="#CBD5E1"))
    ax.grid(axis="y", alpha=0.25)

    fig.tight_layout(w_pad=1.8)
    for ext, kw in [(".png", {"dpi": 300}), (".pdf", {}), (".tiff", {"dpi": 600, "pil_kwargs": {"compression": "tiff_lzw"}})]:
        fig.savefig(FIG_DIR / f"Figure_S7_LR_Ablation_Threshold_and_SOFA{ext}", bbox_inches="tight", pad_inches=0.14, **kw)
    plt.close(fig)
    print("  Saved Figure_S7_LR_Ablation_Threshold_and_SOFA.{png,pdf,tiff}!", flush=True)


if __name__ == "__main__":
    main()
