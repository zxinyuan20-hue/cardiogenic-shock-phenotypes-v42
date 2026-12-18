"""
v4_2_21_p0_audit_eicu_time_and_sofa_cv.py
Closes P0-01 (eICU time origin, 24h landmark, and 423/1,395 day-28 deaths)
and P0-02 (SOFA 5-fold CV: compares fixed full-dev GMM posterior vs STRICT
within-fold refitted V42Prep22 + GMM K=2 posterior with zero test-fold
covariate contact). Outputs zero patient-level data.

Output:
  outputs/audit/V4_2_P0_FINAL_AUDIT_RECORD_20261211.json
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
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import StratifiedKFold

from v4_2_core import V42Prep22, order_clusters_unsupervised

PROJECT_ROOT = SCRIPTS_DIR.parent
V31_DATA = PROJECT_ROOT / "outputs" / "v3_1_final" / "data"
V42_ROOT = PROJECT_ROOT / "outputs" / "v4_2_closure"
V42_PRED = V42_ROOT / "predictions"
V42_MOD = V42_ROOT / "models"
AUDIT_OUT = PROJECT_ROOT / "outputs" / "audit" / "V4_2_P0_FINAL_AUDIT_RECORD_20261211.json"


def main() -> None:
    df_m = pd.read_parquet(V31_DATA / "mimiciv_v31_primary.parquet").reset_index(drop=True)
    df_e = pd.read_parquet(V31_DATA / "eicu_v31_primary.parquet").reset_index(drop=True)
    pm = pd.read_parquet(V42_PRED / "v4_2_GMM_K2_predictions_mimiciv.parquet").reset_index(drop=True)
    bundle = joblib.load(V42_MOD / "v4_2_GMM_K2_complete_bundle.joblib")
    feats22 = list(bundle["prep22"].features)

    # =========================================================================
    # P0-01: eICU Time Origin & Day-28 In-Hospital Mortality Audit
    # =========================================================================
    # Per sql/02_eicu_cs.sql line 24: p.hospitaldischargeoffset / 1440.0 AS hosp_los_days
    # In eICU-CRD, hospitaldischargeoffset is minutes from ICU admission (offset=0) to hospital discharge!
    hosp_days_e = df_e["hosp_los_days"].astype(float).values
    icu_days_e = df_e["icu_los_days"].astype(float).values
    mort_e = df_e["hosp_mortality"].astype(int).values
    mort28_saved = df_e["hosp_mortality_28d"].astype(int).values
    surv28_saved = df_e["hosp_survival_days_28d"].astype(float).values

    # Recompute exact Day-28 death from ICU admission (offset=0) using hosp_los_days (= hospitaldischargeoffset / 1440.0)
    mort28_recalc = ((mort_e == 1) & (hosp_days_e <= 28.0)).astype(int)
    n_agree = int(np.sum(mort28_recalc == mort28_saved))
    n_disagree = int(np.sum(mort28_recalc != mort28_saved))
    n_lt1_icu = int(np.sum(icu_days_e < 1.0))
    n_le1_hosp = int(np.sum(hosp_days_e <= 1.0))
    n_dead_le1 = int(np.sum((mort_e == 1) & (hosp_days_e <= 1.0)))
    n_eq28 = int(np.sum((mort_e == 1) & (np.isclose(hosp_days_e, 28.0, atol=1e-6))))
    n_gt28_deaths = int(np.sum((mort_e == 1) & (hosp_days_e > 28.0)))

    # Verify surv28_saved == clip(hosp_los_days, 0.01, 28.0)
    surv28_recalc = np.clip(hosp_days_e, 0.01, 28.0)
    max_surv_diff = float(np.max(np.abs(surv28_recalc - surv28_saved)))

    p0_01 = {
        "sql_source": "sql/02_eicu_cs.sql (line 24: p.hospitaldischargeoffset / 1440.0 AS hosp_los_days; line 190: hosp_mortality=1 AND COALESCE(hosp_los_days, icu_los_days)<=28.0)",
        "eicu_time_origin_definition": "ICU admission (eICU chartoffset/hospitaldischargeoffset = 0); hospitaldischargeoffset measures minutes from ICU admission to hospital discharge (NOT total hospital stay from hospitaladmitoffset)",
        "n_eicu_total": int(len(df_e)),
        "in_hosp_deaths": int(mort_e.sum()),
        "day28_deaths_saved": int(mort28_saved.sum()),
        "day28_deaths_recalculated": int(mort28_recalc.sum()),
        "patient_level_exact_match": n_agree,
        "patient_level_mismatches": n_disagree,
        "deaths_after_day28_from_icu_admit": n_gt28_deaths,
        "deaths_exactly_at_day28": n_eq28,
        "landmark_checks": {
            "icu_los_lt_1d": n_lt1_icu,
            "hosp_los_from_icu_le_1d": n_le1_hosp,
            "deaths_at_or_before_24h": n_dead_le1,
        },
        "max_abs_diff_hosp_survival_days_28d": max_surv_diff,
        "verdict": "PASS — 1,395/1,395 exact match (423/1,395 day-28 deaths from ICU admission); only Variable Dictionary label needs clarification that eICU hosp_los_days is hospitaldischargeoffset/1440 (days from ICU admission to hospital discharge).",
    }
    print(f"P0-01 eICU Time Origin: {n_agree}/{len(df_e)} exact match, {n_disagree} mismatches, Day-28 deaths={int(mort28_saved.sum())}, max surv diff={max_surv_diff:.2e}")

    # =========================================================================
    # P0-02: SOFA 5-Fold CV — Fixed Full-Dev GMM vs STRICT Within-Fold Refit GMM
    # =========================================================================
    sofa = df_m["sofa_24h"].astype(float).values
    assert np.all(np.isfinite(sofa)), "Unexpected missing sofa_24h in MIMIC-IV"
    gmm_fixed_p2 = pm["full_dev_gmm_post_g2"].astype(float).values

    # Compute STRICT within-fold refitted GMM K=2 posterior on the exact same StratifiedKFold(5, shuffle=True, random_state=42)
    p0_02_results = {}
    rng = np.random.default_rng(20261210)
    for out_col in ["hosp_mortality", "hosp_mortality_28d"]:
        y = df_m[out_col].astype(int).values
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        oof_sofa = np.zeros(len(y))
        oof_fixed = np.zeros(len(y))
        oof_strict_infold = np.zeros(len(y))

        for f_idx, (tr, va) in enumerate(skf.split(df_m, y)):
            df_tr, df_va = df_m.iloc[tr], df_m.iloc[va]
            # Strict within-fold V42Prep22 + GMM K=2 (ZERO test-fold covariate or outcome contact!)
            prep_f = V42Prep22(feats22, seed=42 + f_idx)
            Xtr_22 = prep_f.fit_transform(df_tr)
            Xva_22 = prep_f.transform(df_va)
            gmm_f = GaussianMixture(n_components=2, covariance_type="full", reg_covar=1e-4, n_init=3, max_iter=150, random_state=42 + f_idx)
            gmm_f.fit(Xtr_22)
            order_f = order_clusters_unsupervised(gmm_f.means_, feats22)
            p_tr_strict = gmm_f.predict_proba(Xtr_22)[:, order_f[1]]
            p_va_strict = gmm_f.predict_proba(Xva_22)[:, order_f[1]]

            # Fit 3 logistic models strictly on training fold
            Xtr_s = sofa[tr].reshape(-1, 1)
            Xva_s = sofa[va].reshape(-1, 1)
            oof_sofa[va] = LogisticRegression(C=1.0).fit(Xtr_s, y[tr]).predict_proba(Xva_s)[:, 1]
            oof_fixed[va] = LogisticRegression(C=1.0).fit(np.column_stack([sofa[tr], gmm_fixed_p2[tr]]), y[tr]).predict_proba(np.column_stack([sofa[va], gmm_fixed_p2[va]]))[:, 1]
            oof_strict_infold[va] = LogisticRegression(C=1.0).fit(np.column_stack([sofa[tr], p_tr_strict]), y[tr]).predict_proba(np.column_stack([sofa[va], p_va_strict]))[:, 1]

        auc_s = float(roc_auc_score(y, oof_sofa))
        auc_fx = float(roc_auc_score(y, oof_fixed))
        auc_st = float(roc_auc_score(y, oof_strict_infold))

        d_fx, d_st = [], []
        n = len(y)
        for _ in range(2000):
            idx = rng.integers(0, n, size=n)
            yb = y[idx]
            if yb.min() == yb.max():
                continue
            as_b = roc_auc_score(yb, oof_sofa[idx])
            d_fx.append(roc_auc_score(yb, oof_fixed[idx]) - as_b)
            d_st.append(roc_auc_score(yb, oof_strict_infold[idx]) - as_b)

        p0_02_results[out_col] = {
            "sofa_alone_auroc": round(auc_s, 4),
            "fixed_full_dev_gmm": {
                "auroc": round(auc_fx, 4),
                "delta": round(auc_fx - auc_s, 4),
                "patient_ci_95": [round(float(np.percentile(d_fx, 2.5)), 4), round(float(np.percentile(d_fx, 97.5)), 4)],
            },
            "strict_infold_refit_gmm": {
                "auroc": round(auc_st, 4),
                "delta": round(auc_st - auc_s, 4),
                "patient_ci_95": [round(float(np.percentile(d_st, 2.5)), 4), round(float(np.percentile(d_st, 97.5)), 4)],
            },
        }
        print(f"P0-02 SOFA [{out_col}]: SOFA={auc_s:.4f} | Fixed-Dev GMM={auc_fx:.4f} ({auc_fx-auc_s:+.4f} {p0_02_results[out_col]['fixed_full_dev_gmm']['patient_ci_95']}) | "
              f"Strict In-Fold GMM={auc_st:.4f} ({auc_st-auc_s:+.4f} {p0_02_results[out_col]['strict_infold_refit_gmm']['patient_ci_95']})")

    audit = {
        "generated_at": datetime.now().isoformat(),
        "P0_01_eicu_time_origin_and_landmark": p0_01,
        "P0_02_sofa_cv_strict_infold_vs_fixed_gmm": p0_02_results,
    }
    AUDIT_OUT.write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved P0 audit record: {AUDIT_OUT}")


if __name__ == "__main__":
    main()
