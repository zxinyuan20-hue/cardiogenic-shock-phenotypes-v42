"""Clinical source audit. Inputs are v3.1 locked cohorts, read-only databases and v4.2 labels.
Dependencies pandas numpy pyarrow psycopg2 lifelines scipy sklearn statsmodels. Seed 20261221, no patient-level persistence.
Output JSON/CSV and log under outputs. Run from the project or invoke via Python.
"""
import os,sys
from pathlib import Path
os.chdir(Path(__file__).resolve().parents[1])
import pandas as pd, numpy as np, psycopg2, json, re, hashlib
from pathlib import Path
def cohort(db):return pd.read_parquet(f'outputs/v3_1_final/data/{db}_v31_primary.parquet')
def conn(name):
 # Supply local libpq settings outside this repository.
 c=psycopg2.connect(dbname=os.environ.get('CS_DB_'+name.upper(),name))
 c.set_session(readonly=True)
 return c
def qry(db,s,args=()):
 with db.cursor() as c:
  c.execute("SET LOCAL statement_timeout=180000");c.execute(s,args)
  return pd.DataFrame(c.fetchall(),columns=[x.name for x in c.description])

OUT=Path('outputs/Clinical_source_audit_20261221');OUT.mkdir(exist_ok=True,parents=True)
def log(t):
 with Path('outputs/logs',Path(__file__).stem+'.log').open('a',encoding='utf8') as f:print(t,file=f)
 print(t,flush=True)
def save(k,d):
 (OUT/(k+'.json')).write_text(json.dumps(d,indent=2,ensure_ascii=False,default=lambda x:x.item()),encoding='utf8')

keys=['ami','hf','afib','htn','dm','ckd','copd']
old9=['410','428','42731$','40[1-4]','250','585','49[126]']
old10=['I2[12]','I50','I48','I1[0-3]','E1[013]','N18','J44']
new9=['410','428','4273[12]$','40[1-5]','250','585','49[126]']
new10=['I2[12]','I50','I48','I1[01235]','E0[89]|E1[013]','N18','J44']
def flags(x,idx,pat):
 return pd.DataFrame({k:x.str.contains(t,regex=True,na=False) for k,t in zip(keys,pat)}).groupby(level=0).max().reindex(idx,fill_value=False)
def anyrows(x,idx):return pd.Series(idx.isin(x.index),index=idx)
def summary(a):return a.sum().to_dict()
def quant(x):return [int(x.count()),*x.dropna().quantile([.25,.5,.75]).tolist()]
def check_old(d,df):
 o=d[['hx_'+k for k in keys]].astype(int).copy();o.columns=keys
 assert (df==o).all().all(),(df!=o).sum().to_dict()
def basic(d,f,rev):
 return dict(n=len(d),replayed=summary(f),reviewed=summary(rev),removed=summary(f&~rev),added=summary(rev&~f))
def hospital(b,d,c):
 nw=b=='nwicu';i='nwicu.nwicu_icustays' if nw else 'mimiciv_icu.icustays';prefix='nwicu.nwicu_' if nw else 'mimiciv_hosp.'
 ids=d.index.tolist() if nw else d.index.astype(int).tolist()
 base=f"""select distinct i.stay_id::text id,i.subject_id,i.hadm_id,a.admittime::timestamp t,i.intime::timestamp icut
 from {i} i join {prefix}admissions a using(subject_id,hadm_id) where i.stay_id=any(%s)"""
 z=qry(c,base,(ids,)).set_index('id').loc[d.index];assert z.index.is_unique and z.hadm_id.is_unique
 assert z.subject_id.astype(str).eq(d.patient_id.astype(str)).all()
 dx=qry(c,f"""with b as ({base})
 select distinct b.id,v.seq_num,(a.hadm_id=b.hadm_id) same, b.t-a.dischtime::timestamp gap, a.hadm_id adm, v.icd_version::text ver,upper(replace(trim(v.icd_code),'.','')) code
 from b join {prefix}admissions a on a.subject_id=b.subject_id
 left join {prefix}diagnoses_icd v on v.hadm_id=a.hadm_id and v.subject_id=b.subject_id
 where a.hadm_id=b.hadm_id or (a.dischtime::timestamp < b.t and a.admittime::timestamp<=a.dischtime::timestamp)""",(ids,)).set_index('id')
 ix=dx[dx.same];past=dx[~dx.same];yr=past[past.gap<=pd.Timedelta(days=365)]
 def coded(x,old=False):
  v9,v10=(old9.copy(),old10.copy()) if old else (new9,new10)
  if nw and old:v9[3]='40[123]';v10[3]='I1[012]'
  return flags(x.ver+':'+x.code,d.index,['^(?:9:(?:'+r+')|10:(?:'+s+'))' for r,s in zip(v9,v10)])
 o=coded(ix,True);check_old(d,o);a=coded(ix);p=coded(past);r=coded(yr)
 counts=ix.groupby(level=0).code.count()
 h=basic(d,o,a);h.update(n_codes=quant(counts),versions=ix.ver.value_counts().to_dict(),prior=summary(p),prior365=summary(r),prior_n=past.index.nunique(),prior365_n=yr.index.nunique(),prior_coded_n=past.dropna(subset=['code']).index.nunique(),prior365_coded_n=yr.dropna(subset=['code']).index.nunique(),index_prior=summary(a|p),index_prior365=summary(a|r),coverage_bins={})
 for name,mask in [('1-5',counts<=5),('6-10',counts.between(6,10)),('11+',counts>=11)]:
  g=a.loc[counts.index[mask]];h['coverage_bins'][name]=dict(n=len(g),flags=summary(g))
 if nw:
  h['sofa']=nwsofa(c,base,ids)
 else:
  ch=qry(c,"select distinct i.stay_id::text id, greatest(ch.diabetes_without_cc,ch.diabetes_with_cc) dm, ch.myocardial_infarct mi, ch.congestive_heart_failure hf, ch.renal_disease renal, ch.chronic_pulmonary_disease lung, ch.charlson_comorbidity_index cci from mimiciv_icu.icustays i join mimiciv_derived.charlson ch using(subject_id,hadm_id) where i.stay_id=any(%s)",(ids,)).set_index('id').loc[d.index]
  assert len(ch)==len(d);h['charlson']=dict(n=len(ch),counts=summary(ch.drop(columns='cci')),cci=quant(ch.cci),diabetes_diff=int((a.dm!=ch.dm).sum()))
  s=qry(c,"select stay_id::text id,sofa, respiration,coagulation,liver,cardiovascular,cns,renal from mimiciv_derived.first_day_sofa where stay_id=any(%s)",(ids,)).set_index('id').loc[d.index].astype(float)
  u=s.drop(columns='sofa');assert len(s)==len(d) and u.sum(axis=1).eq(s.sofa).all() and s.sofa.eq(d.sofa_24h).all()
  assert u.stack().between(0,4).all()
  h['sofa']=dict(n=len(s),components=u.count().to_dict(),total=quant(s.sofa),all_six=quant(s.sofa[u.notna().all(axis=1)]),k=u.count(axis=1).value_counts().to_dict(),mismatch=0)
 hist=p.copy();hist['record']=anyrows(past.dropna(subset=['code']),d.index)
 return h,hist
def nwsofa(c,base,ids):
 dic=qry(c,"select label from nwicu.nwicu_d_items where label ~* 'glasgow|gcs|pao2|fio2|urine output'")
 ar=qry(c,f"""with b as ({base})
 select b.id,l.itemid from b join nwicu.nwicu_labevents l using(subject_id,hadm_id)
 where l.charttime::timestamp>=b.icut and l.charttime::timestamp<b.icut+interval '24 hours'
 and l.itemid in ('100002','100014','100020','100339','100029') and l.valuenum ~ '^[0-9]+([.][0-9]+)?$'""",(ids,))
 p=qry(c,f"""with b as ({base}) select b.id,p.itemid,(p.stay_id=b.id) valid from b join nwicu.nwicu_procedureevents p using(subject_id,hadm_id)
 where p.starttime::timestamp>=b.icut and p.starttime::timestamp<b.icut+interval '24 hours' and p.itemid in ('787541','792843')""",(ids,))
 return dict(item_matches=len(dic),lab_n=ar.groupby('itemid').id.nunique().to_dict(),proc_n=p.groupby('itemid').id.nunique().to_dict(),same_stay=p[p.valid].groupby('itemid').id.nunique().to_dict(),joint_three=int(ar[ar.itemid.isin(['100002','100014','100020'])].groupby('id').itemid.nunique().eq(3).sum()))


def eicu(d,c):
 ids=d.index.astype(int).tolist()
 i=qry(c,"select patientunitstayid::text id,uniquepid from eicu.patient where patientunitstayid=any(%s)",(ids,)).set_index('id').loc[d.index];assert i.uniquepid.astype(str).eq(d.patient_id.astype(str)).all()
 dx=qry(c,"select patientunitstayid::text id,lower(diagnosisstring) t,icd9code code,diagnosisoffset atmin from eicu.diagnosis where patientunitstayid=any(%s)",(ids,)).set_index('id')
 ph=qry(c,"select patientunitstayid::text id,lower(pasthistorypath) t,pasthistoryenteredoffset atmin from eicu.pasthistory where patientunitstayid=any(%s)",(ids,)).set_index('id')
 def old(x):
  a=flags(x.t,d.index,['myocardial infarction','heart failure|chf','atrial fibrillation','hypertension','diabetes','chronic kidney|chronic renal','copd'])
  return a|flags(x.code,d.index,['410|I21','428|I50',r'427\.31|I48','401','250','585','496'])
 def clean(x):
  # Disallow explicit negation of HF. Exclude reflex hypertension from systemic disease.
  x=x.copy()
  x['t']=x.t.str.replace(r'without (?:chf|heart failure)\b','',regex=True)
  x.loc[x.t.str.contains('reflex hypertension',na=False),'code']=''
  tx=flags(x.t,d.index,['myocardial infarction',r'heart failure|\bchf\b','atrial fibrillation|atrial flutter',r'^cardiovascular\|(?:vascular|ventricular) disorders\|hypertension(?:\||$)|\|hypertension - kidney transplant$','diabetes mellitus|diabetic ketoacidosis|ketoacidosis/diabetic','chronic kidney disease|chronic renal insufficiency|chronic renal failure|end stage renal disease',r'\bcopd\b|chronic obstructive pulmonary disease'])
  tokens=x.code.fillna('').str.upper().str.replace('.','',regex=False).str.split(r'[,;\s/]+').explode()
  return tx|flags(tokens,d.index,['^(?:'+r+'|'+v+')' for r,v in zip(new9,new10)])
 def hist(x):
  return flags(x.t,d.index,['/myocardial infarction/','/congestive heart failure/','/arrhythmias/atrial fibrillation','/hypertension requiring treatment/','/insulin dependent diabetes/|/non-insulin dependent diabetes/','/renal failure/renal failure - (?:hemodialysis|peritoneal dialysis)','/copd/'])
 o=old(dx);check_old(d,o);a=clean(dx);p=hist(ph);p24=hist(ph[ph.atmin<=1440]);a24=clean(dx[dx.atmin<=1440])
 assessed=ph[ph.t.str.endswith('/past history obtain options/performed',na=False)]
 broad=ph[ph.t.str.contains('/renal insufficiency/|/renal failure/',na=False)]
 pub=a|p
 h=basic(d,o,a);h.update(history=summary(p),history24=summary(p24),dx24=summary(a24),history_performed=assessed.index.nunique(),history_performed24=assessed[assessed.atmin<=1440].index.nunique(),history_any=ph.index.nunique(),history_organ=ph[ph.t.str.contains('/organ systems/',na=False)].index.nunique(),union=summary(pub),union24=summary(p24|a24),added_history=summary(p&~a),missing_history=summary(a&~p),old_not_union=summary(o&~pub),union_not_old=summary(pub&~o),both=summary(a&p),pulmonary_htn_only=int((anyrows(dx[dx.t.str.contains('pulmonary hypertension',na=False)],d.index)&o.htn&~a.htn).sum()),insipidus_only=int((anyrows(dx[dx.t.str.contains('diabetes insipidus',na=False)],d.index)&o.dm&~a.dm).sum()),broad_renal=int((a.ckd|anyrows(broad,d.index)).sum()))
 ap=qry(c,"select patientunitstayid::text id,max(diabetes) dm from eicu.apachepredvar where patientunitstayid=any(%s) group by 1",(ids,)).set_index('id')
 h['without_chf_only']=int((anyrows(dx[dx.t.str.contains('without chf',na=False)],d.index)&o.hf&~a.hf).sum())
 h['apache_check']={'codes':ap.dm.value_counts().to_dict(),'union_extra':int((anyrows(ap[ap.dm==1],d.index)&~pub.dm).sum())}
 p24['record']=anyrows(assessed[assessed.atmin<=1440],d.index)
 return h,p24


def effect(b,d,h):
 from lifelines import CoxPHFitter
 from statsmodels.api import Logit,add_constant
 f=next(Path('outputs/v4_2_closure').rglob('*predictions_'+b+'.parquet'))
 p=pd.read_parquet(f)
 p.index=p.patient_id.astype(str)
 assert p.index.is_unique
 p=p.loc[d.patient_id.astype(str)]
 assert np.array_equal(p.hosp_mortality_28d,d.hosp_mortality_28d)
 g=p['gmm_projected_label' if b=='eicu' else 'full_dev_gmm_label'].values
 assert set(g)=={0,1}
 v=d[['age','sex_male']].copy().astype(float);v['G2']=g
 v['time']=d.hosp_survival_days_28d.astype(float).clip(1,28)
 v['death']=d.hosp_mortality_28d.astype(int)
 out={'counts':v.groupby('G2').death.agg(['sum','size']).to_dict(),'models':{},'available':summary(h)}
 for label,add in [('base',[]),('htn_dm',['record','htn','dm']),('seven',['record']+keys)]:
  w=v.join(h[add].astype(float)) if add else v.copy()
  early=w.copy();early['death']=((early.time<=7)&(early.death==1)).astype(int);early['time']=early.time.clip(upper=7)
  out['models'][label]={}
  for name,u in [('all',w),('early',early),('late',w[w.time>7])]:
   fit=CoxPHFitter(penalizer=.01).fit(u,'time','death')
   row=fit.summary.loc['G2']
   out['models'][label][name]=[len(u),int(u.death.sum()),*[float(row[t]) for t in ('exp(coef)','exp(coef) lower 95%','exp(coef) upper 95%')]]
  # Within-group exploratory associations. Use same three support definitions.
  zz=w.drop(columns=['time','death']).copy()
  zz['cr']=d.creatinine_max.astype(float).fillna(d.creatinine_max.astype(float).median())
  res={}
  for k,threshold in [('mechvent_24h',1),('n_vasoactive_24h',2),('rrt_24h',1)]:
   zz['support']=(d[k].fillna(0)>=threshold).astype(int)
   for g0 in [0,1]:
    aa=zz[zz.G2==g0].drop(columns='G2');yy=d.loc[aa.index,'hosp_mortality'].astype(int)
    lm=Logit(yy,add_constant(aa)).fit(disp=0,maxiter=120)
    assert lm.mle_retvals['converged']
    res[k+str(g0)]=np.exp([lm.params['support'],*lm.conf_int().loc['support']]).tolist()
  out['models'][label]['assoc']=res
 if b=='eicu':prediction(d,p,h)
 save(b+'_sensitivity',out);log([b,{k:t['all'] for k,t in out['models'].items()}])

def prediction(d,p,h):
 # Post hoc model updating in eICU only. Fits on 4 folds and scores unseen hospitals.
 from sklearn.model_selection import GroupKFold
 from sklearn.linear_model import LogisticRegression
 from sklearn.metrics import roc_auc_score
 from scipy.special import logit
 from v4_2_core import fast_weighted_auroc
 idx=d.site_id.astype(str).to_numpy();sites,group=np.unique(idx,return_inverse=True)
 assert len(sites)==127
 splits=list(GroupKFold(n_splits=5).split(d,groups=idx))
 rng=np.random.default_rng(20261221)
 weights=rng.multinomial(len(sites),np.ones(len(sites))/len(sites),size=2000)
 meta={'n_sites':len(sites),'counts':[len(va) for _,va in splits],'reps':len(weights)}
 for yname in ['hosp_mortality','hosp_mortality_28d']:
  y=d[yname].to_numpy(dtype=int);assert (y==p[yname].to_numpy()).all()
  risk=p[yname+'_full_base'].to_numpy()
  orig=logit(np.clip(risk,1e-6,1-1e-6)).reshape(-1,1)
  post=p.gmm_projected_post_g2.to_numpy()
  history=h[['record']+keys].astype(int).values
  cols=[orig,np.column_stack((orig,history)),np.column_stack((orig,history,post))]
  pred=np.zeros((len(d),3))
  for tr,va in splits:
   assert not set(group[tr]).intersection(group[va])
   for j,features in enumerate(cols):
    mdl=LogisticRegression(C=1.0,solver='lbfgs',max_iter=1000,tol=1e-8)
    pred[va,j]=mdl.fit(features[tr],y[tr]).predict_proba(features[va])[:,1]
  assert (pred>0).all() and (pred<1).all()
  auc=[roc_auc_score(y,v) for v in pred.T]
  bs=((pred-y[:,None])**2).mean(axis=0)
  draws=[];bds=[]
  for w in weights:
   wt=w[group].astype(float)
   draws.append([fast_weighted_auroc(y,v,wt) for v in pred.T]);bds.append(np.average((pred-y[:,None])**2,axis=0,weights=wt))
  meta[yname]=dict(original=roc_auc_score(y,risk),auc=auc,brier=bs.tolist(),diff_auc=np.diff(auc).tolist(),diff_brier=np.diff(bs).tolist(),auc_ci=np.quantile(np.diff(draws,axis=1),[.025,.975],axis=0).T.tolist(),brier_ci=np.quantile(np.diff(bds,axis=1),[.025,.975],axis=0).T.tolist())
 log(meta);save('eicu_posthoc_update',meta)


def process(db):
 c=conn('eicu' if db=='eicu' else 'mimiciv')
 try:
  d=cohort(db);d.index=d.patient_stay_id.astype(str)
  assert d.index.is_unique and d.patient_id.is_unique
  hh,sub=(eicu(d,c) if db=='eicu' else hospital(db,d,c))
  save(db,hh);log([db,hh])
 finally:c.rollback();c.close()
 if db!='nwicu' and 'effect' in globals():effect(db,d,sub)
if __name__=='__main__':
 for db in (sys.argv[1:] or ['mimiciv','nwicu','eicu']):process(db)

