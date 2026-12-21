# Clinical phenotypes at 24 hours in cardiogenic shock

**V4.6 | Research software | 22 December 2026**

[Open the local model interface](https://zxinyuan20-hue.github.io/cardiogenic-shock-phenotypes-v42/) · [Single-file HTML](docs/index.html) · [Study settings](config/study_config.yaml)

The repository name is historical. This version separates a 22-input two-group GMM reference, laboratory classifiers that reproduce assignments, and prognostic models for clinical outcomes. The calculator implements only the ten-assay plus age classifier. Its output is an estimate of reference group membership. It cannot estimate death risk or guide treatment.

## Scope and access

No patient records, individual predictions, fitted trees, imputation coefficients, model bundles or clinical database credentials are distributed. Obtain authorized access separately for [MIMIC-IV 2.2](https://physionet.org/content/mimiciv/2.2/), [eICU-CRD 2.0](https://physionet.org/content/eicu-crd/2.0/) and [NWICU 0.1.0](https://physionet.org/content/nwicu-northwestern-icu/0.1.0/). Keep all data, models, logs and exports within approved environments. The code license does not change database terms.

The original search favored this panel for development macro-F1. Prior eICU results informed the post hoc comparison. The leading point estimate does not demonstrate superiority or independent validation of panel selection. NWICU lacks a comparable full reference. Clinical implementation has not been established.

## Input contract

Use Python 3.11 with requirements.txt, installing the matching CPU build of PyTorch separately when reproducing the historical clustering analyses. Run from the repository root. SQL assumes local PostgreSQL schemas and upstream derived tables. For optional database replay, supply libpq connection settings outside the checkout. CS_DB_MIMICIV and CS_DB_EICU can select the local databases. The former also hosts the NWICU schema.

The entry point for 46–49 is an authorized harmonized Parquet per cohort. Use one eligible adult per row, unique patient_id, original analysis ordering, age in years, hosp_mortality, and the fields listed under v2_full_clustering_features and core_lab_features in the YAML as available. Supply sodium_max for the gap calculation. eICU needs site_id and the complete reference feature schema. NWICU needs only the restricted fields. For outcome models also include sex_male, hosp_mortality_28d and prolonged_icu_7d. Use numeric missing values, never zero-fill missing labs. Keep row order constant between commands. Development and eICU row order affects the exact random splits and bootstrap realizations.

The SQL in sql/01–03 and the supplemental queries document source extraction. Apply the plausibility filters in scripts/02_g1_data_quality_audit.py, the 24-hour landmark, at most 50% missing among the specified 14 candidates, and follow-up checks. Use the index hospital death definition with adjudicated timestamps. The supplemental mimiciv query covers the colocated NWICU schema. The V4.3 SQL replay module documents the joins and checks against existing local extracts. Installation of source databases, upstream pivot derivations, adjudication and reconstruction of the exact local analysis order are separate prerequisites. These scripts do not provision the databases or guarantee one-command reconstruction from raw tables.

## Local execution

Set DEV, EICU and NWICU to the three authorized Parquet paths. FIT and RUN must designate separate new directories outside this checkout in private storage. Examples use shell variable syntax.

```sh
python scripts/46_fit.py "$DEV" "$FIT" --eicu "$EICU" --nwicu "$NWICU"
python scripts/47_stability.py "$DEV" "$EICU" "$NWICU" "$RUN" --jobs 1
python scripts/48_evaluate.py "$DEV" "$EICU" "$NWICU" "$RUN"
python scripts/49_sensitivity.py "$DEV" "$EICU" "$RUN"
```

| Module | Private outputs and corresponding analyses |
|---|---|
| 46 | Development-only fit, optional external summaries and cs46.local.json. The two external arguments can both be omitted for export. |
| 47 | 25 repeated outer training folds, 100 paired 80% draws, fixed panels and reranking. Outputs selection.csv, stability.csv and restricted private_runs.npz. Table S13. |
| 48 | Patient-level out-of-fold predictions pooled by repeat, hospital bootstrap for eICU and patient bootstrap for NWICU, joint intervals over six pairs and two metrics, first-repeat restricted CatBoost contrasts. Tables 2, 3, S14–S16. |
| 49 | Twelve-column sensitivity and recall by input completeness. Tables S13 and S15. |

The analysis seed is 42. Five-fold repeats use 42 + 100 × repeat. The training draws use 84000 + draw for sampling and 44000 + draw for refitting. The paired bootstrap uses 2000 draws with seed 44044. The 100 draws overlap. Their variation describes training perturbations. External intervals condition on fitted predictions.

## Calculator

Use the verified docs/index.html offline inside an approved environment. Check the local JSON digest against the trusted file produced by 46_fit.py. The browser checks structure and displays the SHA-256 digest. It cannot certify the training origin. The JSON contains restricted fitted values. Never commit or share it. The page has no remote scoring service, analytics or browser persistence. Loading illustrative inputs alone cannot produce a score. No study weights are embedded.

Use extrema from −6 to +24 hours relative to ICU admission, according to the displayed units. Ten different assays supply eight direct columns and the derived gap. Age supplies the tenth column. The gap is maximum sodium minus maximum chloride minus minimum bicarbonate. It is missing outside 1–60 mEq/L or if any component is missing. The classifier uses a locally fitted iterative imputer followed by binary LightGBM. G2 requires P(G2) > 0.50. The interface requires age and at least one usable laboratory-derived column. The analysis eligibility screen is a separate prerequisite.

## History and clinical extension

Earlier protocols and V4.1/V4.2 scripts document the original model search, seven-assay and four-group analyses, and prognostic comparisons. Their file and output dependencies refer to the original authorized workspace. The older four-group parameter exporter is historical and incompatible with this page. V4.3 modules cover clinical history, first-day SOFA and extended comparisons. They require corresponding private v3_1_final data, raw extracts for source replay and v4_2_closure predictions. The eICU SOFA adapter runs its local SQL in DuckDB. Do not execute helper SQL against production schemas. Modules 46–49 use harmonized inputs directly and do not require these historical output folders. The original authoring environment, manuscript, private results and all exploratory branches are outside this code release.

Run `python scripts/50_check.py` for a data-free structural test. It checks the installed code, SQL dependencies and self-contained calculator. This check does not rerun the clinical analyses.

