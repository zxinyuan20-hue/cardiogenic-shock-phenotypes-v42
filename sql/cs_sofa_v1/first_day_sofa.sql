
WITH labs AS (SELECT patientunitstayid,min(platelets) platelet_min,max(bilirubin) bilirubin_max,max(creatinine) creatinine_max FROM pivoted_lab GROUP BY 1),
gcs AS (SELECT patientunitstayid,min(gcs) gcs_min FROM pivoted_score WHERE gcs BETWEEN 3 AND 15 GROUP BY 1),
bp AS (SELECT patientunitstayid,min(map) map_min FROM pivoted_blood_pressure_eicu WHERE map>0 AND map<300 GROUP BY 1),
uo AS (SELECT patientunitstayid,sum(urineoutput) urine_ml,count(urineoutput) urine_records,count(DISTINCT floor(chartoffset/60)) urine_hour_bins FROM (SELECT DISTINCT patientunitstayid,chartoffset,urineoutput FROM pivoted_uo WHERE urineoutput>=0) GROUP BY 1),
pf AS (SELECT b.patientunitstayid, min(b.pao2/b.fio2) pf_min,
 min(CASE WHEN v.patientunitstayid IS NOT NULL THEN b.pao2/b.fio2 END) pf_vent_min
 FROM pivoted_bg b LEFT JOIN pivoted_vent_eicu v ON b.patientunitstayid=v.patientunitstayid AND b.chartoffset>=v.starttime AND b.chartoffset<=v.endtime
 WHERE b.pao2>0 AND b.fio2 BETWEEN 0.20 AND 1.0 GROUP BY 1),
ne AS (SELECT patientunitstayid,max(rate_norepinephrine) ne FROM norepinephrine_info_eicu WHERE rate_norepinephrine>0 GROUP BY 1),
ep AS (SELECT patientunitstayid,max(rate_epinephrine) ep FROM epinephrine_info_eicu WHERE rate_epinephrine>0 GROUP BY 1),
dp AS (SELECT patientunitstayid,max(rate_dopamine) dp FROM dopamine_info_eicu WHERE rate_dopamine>0 GROUP BY 1),
db AS (SELECT patientunitstayid,max(rate_dobutamine) db FROM dobutamine_info_eicu WHERE rate_dobutamine>0 GROUP BY 1),
minimum_score AS (SELECT patientunitstayid,max(CASE WHEN drug IN ('ne','ep') THEN 3 ELSE 2 END) min_drug_score FROM dose GROUP BY 1),
comp AS (SELECT c.patientunitstayid id,labs.* EXCLUDE(patientunitstayid),gcs_min,map_min,urine_ml,urine_records,urine_hour_bins,pf_min,pf_vent_min,ne,ep,dp,db,min_drug_score,
 CASE WHEN pf_vent_min<100 THEN 4 WHEN pf_vent_min<200 THEN 3 WHEN pf_min<300 THEN 2 WHEN pf_min<400 THEN 1 WHEN pf_min IS NOT NULL THEN 0 END respiration,
 CASE WHEN platelet_min<20 THEN 4 WHEN platelet_min<50 THEN 3 WHEN platelet_min<100 THEN 2 WHEN platelet_min<150 THEN 1 WHEN platelet_min IS NOT NULL THEN 0 END coagulation,
 CASE WHEN bilirubin_max>=12 THEN 4 WHEN bilirubin_max>=6 THEN 3 WHEN bilirubin_max>=2 THEN 2 WHEN bilirubin_max>=1.2 THEN 1 WHEN bilirubin_max IS NOT NULL THEN 0 END liver,
 CASE WHEN dp>15 OR ne>0.1 OR ep>0.1 THEN 4 WHEN dp>5 OR ne>0 OR ep>0 OR min_drug_score>=3 THEN 3 WHEN dp>0 OR db>0 OR min_drug_score>=2 THEN 2 WHEN map_min<70 THEN 1 WHEN map_min IS NOT NULL THEN 0 END cardiovascular,
 CASE WHEN gcs_min<6 THEN 4 WHEN gcs_min<10 THEN 3 WHEN gcs_min<13 THEN 2 WHEN gcs_min<15 THEN 1 WHEN gcs_min=15 THEN 0 END cns,
 CASE WHEN creatinine_max>=5 OR urine_ml<200 THEN 4 WHEN creatinine_max>=3.5 OR urine_ml<500 THEN 3 WHEN creatinine_max>=2 THEN 2 WHEN creatinine_max>=1.2 THEN 1 WHEN creatinine_max IS NOT NULL OR urine_ml IS NOT NULL THEN 0 END renal,
 CASE WHEN creatinine_max>=5 THEN 4 WHEN creatinine_max>=3.5 THEN 3 WHEN creatinine_max>=2 THEN 2 WHEN creatinine_max>=1.2 THEN 1 WHEN creatinine_max IS NOT NULL THEN 0 END renal_creatinine_only
 FROM icustay_detail c LEFT JOIN minimum_score USING(patientunitstayid) LEFT JOIN labs USING(patientunitstayid) LEFT JOIN gcs USING(patientunitstayid) LEFT JOIN bp USING(patientunitstayid) LEFT JOIN uo USING(patientunitstayid) LEFT JOIN pf USING(patientunitstayid) LEFT JOIN ne USING(patientunitstayid) LEFT JOIN ep USING(patientunitstayid) LEFT JOIN dp USING(patientunitstayid) LEFT JOIN db USING(patientunitstayid))
SELECT * FROM comp
