from v4_3_00_settings import *

import importlib,ast,psycopg2
from v4_2_39_diagnosis_source_audit import conn
clean=importlib.import_module("02_g1_data_quality_audit").clean_plausibility
extra={k:Path(f'sql/supplement_{k}.sql').read_text(encoding='utf8') for k in ['mimiciv','eicu']}
def extract(c,sql):
 with c.cursor() as cur:
  cur.execute("set local statement_timeout=720000");cur.execute(sql)
  return pd.DataFrame(cur.fetchall(),columns=[x.name for x in cur.description])
def compare(a,b,keys):
 dif={}
 for k in keys:
  if k in ['site_id','patient_id','patient_stay_id','cohort']:v=a[k].astype(str).values!=b[k].astype(str).values
  else:v=~np.isclose(a[k].astype(float),b[k].astype(float),atol=1e-7,rtol=1e-8,equal_nan=True)
  if v.sum():dif[k]=int(v.sum())
 return dif
for db in (sys.argv[1:] or dbs):
 c=conn('eicu' if db=='eicu' else 'mimiciv')
 log(['extract',db])
 try:
  path=next(Path('sql').glob('0?_'+db+'_cs.sql'))
  raw=extract(c,path.read_text(encoding='utf-8-sig'))
  raw.index=raw.patient_stay_id.astype(str);o=pd.read_parquet(f'data/raw/{db}_raw.parquet');o.index=o.patient_stay_id.astype(str)
  assert raw.index.is_unique and raw.patient_id.is_unique and set(raw.index)==set(o.index)
  r=dict(n=len(raw),raw_disagreement=compare(raw,o.loc[raw.index],raw.columns),sql_sha=sha(path))
  z,outliers=clean(raw,cfg['plausibility_bounds'])
  z=z[z.landmark_24h_eligible.eq(1)].copy();r['landmark']=len(z)
  z=z[z[cfg['clustering_features']].isna().mean(axis=1)<=.5].copy();r['post_missing']=len(z)
  if db in ('eicu','nwicu'):
   q=extract(c,extra['eicu' if db=='eicu' else 'mimiciv']).set_index('patient_stay_id')
   assert q.index.is_unique
   for k in q.columns:z[k.removeprefix('v3_')]=q[k].reindex(z.index).fillna(0) if db=='eicu' else q[k].reindex(z.index)
  z=z[(z.hosp_los_days.astype(float)>1)&(z.hosp_survival_days_28d.astype(float)>1)]
  y=df(db);y.index=y.patient_stay_id.astype(str)
  r['key_diff']=len(set(z.index)^set(y.index));r['final']=len(z)
  cols=full+['patient_id','site_id','hosp_mortality','hosp_mortality_28d','hosp_survival_days_28d','prolonged_icu_7d','sofa_24h']+(['cs_dx_by_24h'] if db=='eicu' else [])
  r['frozen_disagreement']=compare(z.loc[y.index],y,cols);r['n_checked']=len(cols)
  save(A/(db+'_raw_replay.json'),r);log([db,r])
 finally:c.rollback();c.close()

