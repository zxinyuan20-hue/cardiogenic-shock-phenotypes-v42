
        SELECT patientunitstayid::text AS patient_stay_id,
               CASE WHEN MIN(diagnosisoffset) <= 1440 THEN 1 ELSE 0 END AS cs_dx_by_24h
        FROM eicu.diagnosis
        WHERE LOWER(diagnosisstring) LIKE '%cardiogenic shock%'
           OR icd9code LIKE '%785.51%' OR icd9code LIKE '%R57.0%'
        GROUP BY patientunitstayid;
    