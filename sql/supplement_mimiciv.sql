
        WITH cs_adm AS (
            SELECT DISTINCT subject_id, hadm_id FROM nwicu.nwicu_diagnoses_icd
            WHERE (icd_version::text = '9' AND REPLACE(icd_code, '.', '') = '78551')
               OR (icd_version::text = '10' AND REPLACE(icd_code, '.', '') LIKE 'R570%')
        ),
        icu AS (
            SELECT i.stay_id::text AS patient_stay_id,
                   i.intime::timestamp AS intime,
                   i.los::numeric AS icu_los_days,
                   a.dischtime::timestamp AS dischtime,
                   a.deathtime::timestamp AS deathtime,
                   UPPER(COALESCE(a.discharge_location, '')) AS disch_loc,
                   ROW_NUMBER() OVER (PARTITION BY i.subject_id ORDER BY i.intime::timestamp) AS rn
            FROM nwicu.nwicu_icustays i
            JOIN cs_adm c ON i.hadm_id = c.hadm_id
            JOIN nwicu.nwicu_admissions a ON i.hadm_id = a.hadm_id
        )
        SELECT
            patient_stay_id,
            CASE WHEN disch_loc = 'EXPIRED' OR (deathtime IS NOT NULL AND deathtime <= dischtime) THEN 1 ELSE 0 END AS v3_hosp_mortality,
            GREATEST(COALESCE(EXTRACT(EPOCH FROM (dischtime - intime))/86400.0, icu_los_days), 0.0) AS v3_hosp_los_days,
            CASE
                WHEN (disch_loc = 'EXPIRED' OR (deathtime IS NOT NULL AND deathtime <= dischtime))
                 AND COALESCE(EXTRACT(EPOCH FROM (LEAST(COALESCE(deathtime, dischtime), dischtime) - intime))/86400.0, icu_los_days) <= 28.0
                THEN 1 ELSE 0
            END AS v3_hosp_mortality_28d,
            LEAST(
                GREATEST(
                    CASE
                        WHEN (disch_loc = 'EXPIRED' OR (deathtime IS NOT NULL AND deathtime <= dischtime)) AND deathtime IS NOT NULL
                        THEN EXTRACT(EPOCH FROM (LEAST(deathtime, dischtime) - intime))/86400.0
                        ELSE COALESCE(EXTRACT(EPOCH FROM (dischtime - intime))/86400.0, icu_los_days)
                    END,
                    0.01
                ),
                28.0
            ) AS v3_hosp_survival_days_28d
        FROM icu WHERE rn = 1;
    