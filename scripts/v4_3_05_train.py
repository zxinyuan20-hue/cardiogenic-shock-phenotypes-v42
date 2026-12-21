from v4_3_00_settings import *

from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.base import clone
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer
from v4_2_core import V42Prep22,make_cb_prog
from v4_2_01_gmm_k2_closure import fit_gmm_ordered,predict_gmm_ordered
import joblib
targets=['hosp_mortality','hosp_mortality_28d']
def inputs(b):
 d=df(b);p=pred(b)
 assert p.patient_id.astype(str).equals(d.patient_id.astype(str))
 h=pd.read_parquet(P/(b+'_history.parquet'));assert list(h.index)==list(d.patient_stay_id.astype(str))
 assert not h.isna().any().any() and h.shape[1]==8
 d=d.copy()
 for f in h:d['prior_'+f]=h[f].values
 if b=='eicu':
  s=pd.read_parquet(P/'eicu_sofa.parquet')
  assert s.index.is_unique and set(s.index)==set(h.index);d['sofa_24h']=s.loc[h.index,'score'].values
 return d
hist=['prior_'+k for k in ['ami','hf','afib','htn','dm','ckd','copd','record']]
models={'A':['age','sex_male'],'B':['age','sex_male']+hist,'C':['sofa_24h'],'D':restricted,'E':full,'F':full+hist}
def run():
 data={b:inputs(b) for b in dbs}
 m,e,n=[data[b] for b in dbs]
 split=StratifiedKFold(5,shuffle=True,random_state=seed)
 folds=list(split.split(m,m.hosp_mortality));o=pred('mimiciv')
 results={b:{} for b in dbs};memo=[]
 for f,(tr,va) in enumerate(folds+[(np.arange(len(m)),None)]):
  internal=va is not None
  sd=seed+f if internal else seed;train=m.iloc[tr]
  if internal:
   assert not set(train.patient_id)&set(m.iloc[va].patient_id)
   assert (o.outer_fold.iloc[va]==f).all()
  prep=V42Prep22(cl,seed=sd)
  x=prep.fit_transform(train)
  gm,order,_,po=fit_gmm_ordered(x,cl,seed=sd)
  tests={'mimiciv':m.iloc[va]} if internal else {'eicu':e,'nwicu':n}
  g={k:predict_gmm_ordered(gm,order,prep.transform(d))[1] for k,d in tests.items() if k!='nwicu'}
  if internal:
   diff=float(np.mean(np.argmax(g['mimiciv'],axis=1)!=o.oof_fold_ref_gmm_label.iloc[va]))
  else:
   diff=max(float(np.max(abs(po[:,1]-o.full_dev_gmm_post_g2))),float(np.max(abs(g['eicu'][:,1]-pred('eicu').gmm_projected_post_g2))))
  log(['fold',f,len(tr),'GMM max difference',diff])
  assert diff<1e-6
  memo.append([f,len(tr),diff])
  for fam in ['LR','CB']:
   for model,cols in models.items():
    if fam=='CB' and model not in ['E','F']:continue
    assert len(set(cols))==len(cols)
    xx=train[cols].astype(float).values
    for add in [0,1]:
     # LR uses one probability. CB uses the original two posterior columns.
     start=1 if fam=='LR' else 0
     X=np.column_stack([xx,po[:,start:]]) if add else xx
     for y in targets:
      est=(make_pipeline(IterativeImputer(max_iter=10,random_state=sd),StandardScaler(),LogisticRegression(C=.5,solver='lbfgs',max_iter=2000,tol=1e-8)) if fam=='LR' else make_cb_prog(sd))
      est.fit(X,train[y].astype(int))
      name=f"{y}_{fam}_{model}_{add}"
      for b,d in tests.items():
       if b=='nwicu' and (model not in ['A','B','D'] or add):continue
       xt=d[cols].astype(float).values
       if add:xt=np.column_stack([xt,g[b][:,start:]])
       pr=est.predict_proba(xt)[:,1]
       if internal:results[b].setdefault(name,np.full(len(m),np.nan))[va]=pr
       else:results[b][name]=pr
      if not internal and fam=='CB' and model=='F':joblib.dump(est,P/(name+'.joblib'))
  log(['fit',f,'complete'])
 for b,out in results.items():
  old=pred(b)
  if b!='nwicu':
   for y in targets:
    for a,val in enumerate(['base','enh']):
     err=float(np.max(abs(out[f'{y}_CB_E_{a}']-old[y+'_full_'+val])))
     log(['E replay',b,y,a,err]);assert err<1e-6
  tab=pd.DataFrame(out)
  assert not tab.isna().any().any() and tab.shape==(len(data[b]),6 if b=='nwicu' else 32)
  tab.index=data[b].patient_stay_id.astype(str)
  tab.to_parquet(P/(b+'_pred.parquet'))
 save(A/'training.json',dict(folds=memo,inputs=models,seed=seed,augmentation='LR G2 only, CB G1 and G2',clinical_history='before index discharge boundary for earlier stays or eICU entered <=1440',exclusions='No index diagnoses'))
if __name__=='__main__':run()

