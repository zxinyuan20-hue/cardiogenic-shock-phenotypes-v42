"""V4.6. Patient-disjoint development refits. Python 3.11, see requirements.txt.
Inputs: user-supplied harmonized cohorts, in analysis order. All generated output stays private.
"""
import os
from pathlib import Path
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']: os.environ[k]='1'
import json, yaml, numpy as np, pandas as pd, lightgbm as lgb
from sklearn.mixture import GaussianMixture
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer
from sklearn.metrics import f1_score,roc_auc_score,average_precision_score
from v4_2_core import V42Prep22, order_clusters_unsupervised, make_estimator, make_cb_prog, count_raw_labs
ROOT=Path(__file__).resolve().parents[1]
cfg=yaml.safe_load((ROOT/'config/study_config.yaml').read_text(encoding='utf-8-sig'))
cl=cfg['v2_full_clustering_features'];pool=cfg['core_lab_features']
ag='aniongap_std';deps=['sodium_min','chloride_max','bicarbonate_min']
labs=[k for k in pool if k not in [ag,'age']]
eight='bicarbonate_min bilirubin_max bun_max calcium_min chloride_max creatinine_max potassium_max sodium_min aniongap_std'.split()
ten='age aniongap_std bilirubin_max bun_max calcium_min chloride_max creatinine_max glucose_max hemoglobin_min potassium_max'.split()
C={'8':sorted(eight),'8A':sorted(eight+['age']),'10':ten,'14':sorted(pool)}
def load(path):
 d=pd.read_parquet(path)
 if not d.patient_id.is_unique or d.patient_id.isna().any():raise ValueError('One row per patient required')
 gap=d.sodium_max-d.chloride_max-d.bicarbonate_min
 gap=gap.where(gap.between(1,60))
 if ag in d and not np.allclose(d[ag],gap,equal_nan=True):raise ValueError('Reconcile derived gap')
 d[ag]=gap
 return d
def train(d,y,c,sd=42):
 im=IterativeImputer(random_state=sd,max_iter=100)
 x=im.fit_transform(d[c].astype(float).to_numpy())
 if im.n_iter_>=100 or x.shape[1]!=len(c):raise ValueError('Check imputation')
 model=make_estimator('LightGBM',2,sd).set_params(n_jobs=1).fit(x,y)
 return im,model
def predict(fit,d,c):
 return fit[1].booster_.predict(fit[0].transform(d[c].astype(float).to_numpy()),num_threads=1)
def export(fit,path):
 im,model=fit
 def flatten(t):
  if 'leaf_value' in t:return t['leaf_value']
  assert t['decision_type']=='<=' and t['missing_type']!='Zero'
  return [t['split_feature'],float(t['threshold']),flatten(t['left_child']),flatten(t['right_child'])]
 obj=dict(schema='cs46-local-v1',columns=ten,initial=im.initial_imputer_.statistics_.tolist(),
          steps=[[int(i),j.tolist(),float(r.intercept_),r.coef_.tolist()] for i,j,r in im.imputation_sequence_],
          trees=[flatten(z['tree_structure']) for z in model.booster_.dump_model()['tree_info']])
 path.write_text(json.dumps(obj,separators=(',',':'),allow_nan=False),encoding='utf8')
def split(m,k):
 if k<0:return np.arange(len(m)),np.array([],int),42
 if k<25:
  r,i=divmod(k,5)
  a,b=list(StratifiedKFold(5,shuffle=True,random_state=42+100*r).split(m,m.hosp_mortality))[i]
  return a,b,42+100*r+i
 a=np.random.default_rng(84000+k-25).choice(len(m),int(.8*len(m)),replace=False)
 return a,np.setdiff1d(np.arange(len(m)),a),44000+k-25

def ref(d,e,sd):
 pre=V42Prep22(cl,seed=sd);pre.imputer_.set_params(max_iter=100)
 x=pre.fit_transform(d);gm=GaussianMixture(n_components=2,covariance_type='full',n_init=3,reg_covar=1e-4,max_iter=150,random_state=sd).fit(x)
 assert gm.converged_ and pre.imputer_.n_iter_<100
 order=order_clusters_unsupervised(gm.means_,cl)
 return gm.predict_proba(x)[:,order].argmax(1),(gm.predict_proba(pre.transform(e))[:,order][:,1]>.5).astype(int),pre.imputer_.n_iter_
def elastic(d,y,sd):
 x=IterativeImputer(random_state=sd,max_iter=30).fit_transform(d[pool].astype(float))
 en=LogisticRegression(penalty='elasticnet',solver='saga',l1_ratio=.5,C=.5,tol=1e-3,max_iter=2000,random_state=sd).fit(StandardScaler().fit_transform(x),y)
 assert en.n_iter_.max()<2000
 order=[pool[i] for i in np.argsort(-abs(en.coef_[0]))];out=[]
 for c in order:
  if c==ag:out.extend([v for v in order if v in deps and v not in out])
  elif c in labs and c not in out:out.append(c)
 assert set(out)==set(labs)
 return out
def cols(order,k,age,gap):
 x=order[:k]+(['age'] if age else [])
 if gap and set(deps)<=set(x):x.append(ag)
 assert count_raw_labs(x)[0]==k
 return tuple(sorted(x))
def rank_panels(d,y,sd):
  x=IterativeImputer(random_state=sd,max_iter=100).fit_transform(d[pool].astype(float))
  mdl=lgb.LGBMClassifier(objective='binary',num_class=1,n_estimators=120,learning_rate=.05,num_leaves=15,random_state=sd,verbose=-1,n_jobs=1).fit(x,y)
  imp=abs(mdl.booster_.predict(x,pred_contrib=True,num_threads=1)[:,:-1]).mean(0)
  rank=[pool[i] for i in np.argsort(-imp)]
  en=elastic(d,y,sd);sh=[]
  for c in rank:
   if c==ag:sh.extend([u for u in rank if u in deps and u not in sh])
   elif c in labs and c not in sh:sh.append(c)
  panels={'SHAPcol':sorted(rank[:10]),'AgeFixed':sorted(['age']+[c for c in rank if c!='age'][:9]),'Full':C['14']}
  for m,v in [('EN',en),('SHAP',sh)]:
   for size in [8,10]:panels[m+str(size)]=list(cols(v,size,1,1))
  return panels
