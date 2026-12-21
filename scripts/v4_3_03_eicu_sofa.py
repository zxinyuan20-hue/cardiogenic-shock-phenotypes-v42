"""eICU first-day SOFA reconstruction for description and exploratory comparator C.
Packages: psycopg2, pandas, numpy, duckdb, pyarrow. Local read-only eICU connection via libpq.
Inputs: original 1395 stay keys, SQL snapshot from the local score_v02 adapter. Aggregate report and private score file for local modeling.
"""
from pathlib import Path
import json,hashlib,os,sys,re,zipfile,shutil
ROOT=Path(__file__).resolve().parents[1]
os.chdir(ROOT)
OLD=Path('outputs/BMC_MIDM_TNR_20261221'); SRC=OLD/'submission'
B=Path('outputs/BMC_MIDM_Clinical_20261221')
F=B/'submission'; Q=B/'audit'; G=Path('outputs/v4_3_clinical/audit')
J=Path('outputs/BMC_MIDM_journal_20261221'); O=J/'submission'
S=Path('outputs/BMC_MIDM_submission')
V=Path('outputs/v4_2_closure')
for x in [G,Path("outputs/logs")]:x.mkdir(exist_ok=True,parents=True)
read=lambda p:json.loads(p.read_text(encoding='utf8'))
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def log(x):
    with (Path('outputs/logs')/(Path(__file__).stem+'.log')).open('a',encoding='utf8') as f:print(x,file=f)
    print(x,flush=True)
TNR='Times New Roman'
Path('outputs/v4_3_clinical/private').mkdir(exist_ok=True,parents=True)

import psycopg2,pandas as pd,numpy as np,duckdb
SQL=ROOT/'sql'/'cs_sofa_v1'
ids=pd.read_parquet('outputs/v3_1_final/data/eicu_v31_primary.parquet',columns=['patient_stay_id']).patient_stay_id.astype(int).tolist()
assert len(ids)==len(set(ids))==1395
con=duckdb.connect(':memory:');con.execute("set threads=2")
deps=['pivoted_blood_pressure_eicu','pivoted_vent_eicu']
pg=psycopg2.connect(dbname=os.environ.get('CS_DB_EICU','eicu'),connect_timeout=8)
pg.set_session(readonly=True,isolation_level='REPEATABLE READ')
report={'n':len(ids),'source':'eicu','window':'[0,1440) min','queries':{},'sql_hashes':{f.name:sha(f) for f in SQL.iterdir() if f.is_file()}}
try:
 with pg.cursor() as cur:
    cur.execute('SET LOCAL statement_timeout=210000')
    for key,q in read(SQL/'source_queries.json').items():
        if key=="medication":continue
        assert q.lower().startswith('select ') and ';' not in q
        cur.execute(q,(ids,))
        df=pd.DataFrame.from_records(cur.fetchall(),columns=[c.name for c in cur.description])
        num=['patientunitstayid','infusiondrugid','infusionoffset','cplgeneralid','cplitemoffset','observationoffset','chartoffset','entryoffset','unitdischargeoffset','admissionweight','dischargeweight','drugstartoffset','drugstopoffset','drugorderoffset']
        if key.startswith(('pivoted_','vital')):num+=list(df.columns.difference(['o2_device','temperaturelocation','delirium_scale','sedation_scale']))
        for c in set(num)&set(df):df[c]=pd.to_numeric(df[c],errors='coerce')
        for c in ['drugname','drugrate','infusionrate','drugamount','volumeoffluid','patientweight','dosage','drugordercancelled','age','cplitemvalue','activeupondischarge']:
            if c in df:df[c]=df[c].fillna('').astype(str)
        df=df.drop_duplicates()
        assert set(df.patientunitstayid)<=set(ids)
        if key=='icustay_detail':assert len(df)==df.patientunitstayid.nunique()==len(ids)
        if key=='pivoted_bg':assert (df.fio2.dropna()<=1).all()
        report['queries'][key]=[len(df),df.patientunitstayid.nunique()]
        log([key,*report['queries'][key]])
        con.register('staging',df)
        con.execute('CREATE TEMP TABLE '+key+' AS SELECT * FROM staging')
        con.unregister('staging')
finally:pg.rollback();pg.close()
for dep in deps:
    query=(SQL/(dep+'.sql')).read_text(encoding='utf8')
    con.execute(query.split(';',1)[1] if query.startswith('DROP TABLE') else query)
    log(dep)
# Only explicit infusion units. Do not infer concentration from a drug name or assume weight.
con.execute("""
CREATE TEMP TABLE dose AS
WITH raw AS (
 SELECT i.patientunitstayid,lower(trim(drugname)) nm,try_cast(drugrate AS DOUBLE) rate,
    CASE WHEN admissionweight BETWEEN 20 AND 350 THEN admissionweight END wt
 FROM infusiondrug i JOIN icustay_detail USING(patientunitstayid)
 WHERE isfinite(try_cast(drugrate AS DOUBLE)) AND try_cast(drugrate AS DOUBLE)>0
), spec AS (
 SELECT *, CASE WHEN nm LIKE '%norepinephrine%' OR nm LIKE '%levophed%' THEN 'ne'
 WHEN nm LIKE '%epinephrine%' THEN 'ep'
 WHEN nm LIKE '%dobutamine%' THEN 'db' WHEN nm LIKE '%dopamine%' THEN 'dp' END drug
 FROM raw WHERE nm NOT LIKE '%volume%'
)
SELECT patientunitstayid, drug, CASE
 WHEN ends_with(nm,'(mcg/kg/min)') THEN rate
 WHEN ends_with(nm,'(mcg/min)') THEN rate/wt
 WHEN ends_with(nm,'(mcg/kg/hr)') THEN rate/60
 WHEN ends_with(nm,'(mcg/hr)') THEN rate/60/wt
 WHEN ends_with(nm,'(mg/hr)') THEN 1000*rate/60/wt
 WHEN ends_with(nm,'(mg/kg/min)') THEN 1000*rate END AS dose
FROM spec WHERE drug IS NOT NULL""")
for short,longname in [('dp','dopamine'),('ne','norepinephrine'),('ep','epinephrine'),('db','dobutamine')]:
    con.execute(f"""CREATE TEMP TABLE {longname}_info_eicu AS SELECT patientunitstayid,
        dose rate_{longname} FROM dose WHERE drug='{short}'""")
report['drug_known_or_unknown']=con.execute("select drug,count(distinct patientunitstayid),count(distinct patientunitstayid) filter(where dose is null) from dose group by drug order by drug").fetchall()

x=con.execute((SQL/'first_day_sofa.sql').read_text(encoding='utf8')).df()
assert len(x)==len(ids) and set(x.id)==set(ids)
cols=['respiration','coagulation','liver','cardiovascular','cns','renal']
a=x[cols].astype(float)
assert a.stack().between(0,4).all()
n=a.notna().sum(axis=1);s=a.sum(axis=1,min_count=1)
def stats(x):
    v=x.dropna()
    return [len(v),*v.quantile([.25,.5,.75]).tolist()]
report['components']=a.count().to_dict()
report['k_available']=n.value_counts().sort_index().to_dict()
report['total_available_domains_zero_missing']=stats(s)
report['all_six']=stats(s[n==6])
report['five_plus']=stats(s[n>=5])
report['creatinine_only']=stats((s-a.renal.fillna(0)+x.renal_creatinine_only.fillna(0)).astype(float))
report['uo_records']=stats(x.urine_records)
report['urine_under_500_lt6_bins']=int(((x.urine_ml<500)&(x.urine_hour_bins<6)).sum())
report['drug_dose_converted']={k:int(x[k].count()) for k in ['ne','ep','dp','db']}
report['no_inputs']=int((n==0).sum())
for c in cols:log([c,stats(a[c])])
# Cross-check every subscore using a second implementation.
def ordered(cases):
    return np.select([p.fillna(False).astype(bool).to_numpy() for p in cases],[4,3,2,1],default=0)
calc=[ordered([x.pf_vent_min<100,x.pf_vent_min<200,x.pf_min<300,x.pf_min<400]),
ordered([x.platelet_min<z for z in [20,50,100,150]]),
ordered([x.bilirubin_max>=z for z in [12,6,2,1.2]]),
ordered([(x.dp>15)|(x['ne']>.1)|(x.ep>.1),(x.dp>5)|(x['ne']>0)|(x.ep>0)|(x.min_drug_score>=3),(x.dp>0)|(x.db>0)|(x.min_drug_score>=2),x.map_min<70]),
ordered([x.gcs_min<z for z in [6,10,13,15]]),
ordered([(x.creatinine_max>=5)|(x.urine_ml<200),(x.creatinine_max>=3.5)|(x.urine_ml<500),x.creatinine_max>=2,x.creatinine_max>=1.2])]
np.testing.assert_array_equal(a.fillna(0).values,np.column_stack(calc))
unk=con.execute("select distinct patientunitstayid from dose where dose is null and drug != 'db'").df()
hi=s.copy(); idx=x.id.isin(unk.patientunitstayid)
hi[idx]+=4-a.loc[idx,'cardiovascular']
report['upper_unconverted']=stats(hi)
report['upper_changed']=int((hi!=s).sum())
report['drug_unknown_n']=len(unk)
report['verified_components']=6*len(ids)
previous=read(Q/'eicu_sofa.json') if (Q/'eicu_sofa.json').exists() else {}
for key in ('all_six','components','total_available_domains_zero_missing','five_plus','upper_unconverted','creatinine_only','drug_unknown_n','upper_changed'):
    if previous:assert previous[key]==report[key],key

def compare(v):return dict(distribution=stats(v),different=int((v!=s).sum()),lower=int((v<s).sum()),higher=int((v>s).sum()))
report['renal_creat_check']=compare(s-a.renal.fillna(0)+x.renal_creatinine_only.fillna(0))
report['renal_sparse_check']=compare(s.where(~(x.urine_hour_bins<6),s-a.renal.fillna(0)+x.renal_creatinine_only.fillna(0)))
report['cv_identified_dose_only']=compare(s-a.cardiovascular.fillna(0)+ordered([(x.dp>15)|(x['ne']>.1)|(x.ep>.1),(x.dp>5)|(x['ne']>0)|(x.ep>0),(x.dp>0)|(x.db>0),x.map_min<70]))
report['pf_no_support_upgrade']=compare(s-a.respiration.fillna(0)+np.select([(x.pf_min<300).fillna(False),(x.pf_min<400).fillna(False)],[2,1],0))
g=con.execute('select patientunitstayid,min(gcs) filter(where entryoffset<1440) g1,min(gcs) filter(where entryoffset<1440 and coalesce(gcs_unable,0)=0 and coalesce(gcs_intub,0)=0) g2 from pivoted_score where gcs between 3 and 15 group by 1').df()
for k in ('g1','g2'):
    v=x.id.map(g.set_index('patientunitstayid')[k])
    report['gcs_'+k]=dict(n=int(v.count()),**compare(s-a.cns.fillna(0)+ordered([v<t for t in [6,10,13,15]])))
report['pf_vent_n']=int(x.pf_vent_min.count())
report['cv_no_rate_but_vaso_record']=int((x.min_drug_score.isna()&x.id.isin(pd.read_parquet('outputs/v3_1_final/data/eicu_v31_primary.parquet').query('n_vasoactive_24h>0').patient_stay_id.astype(int))).sum())
report['check_repeat']=True
score=pd.Series(s.values,index=x.id.astype(str).values,name="score")
score.loc[list(map(str,ids))].to_frame().to_parquet('outputs/v4_3_clinical/private/eicu_sofa.parquet')
log(report['total_available_domains_zero_missing'])
(G/'sofa_eicu_repeat.json').write_text(json.dumps(report,indent=2,default=int),encoding='utf8')


