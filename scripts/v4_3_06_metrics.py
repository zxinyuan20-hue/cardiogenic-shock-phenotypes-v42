from v4_3_00_settings import *

from scipy.special import logit
from sklearn.metrics import roc_auc_score,average_precision_score
import statsmodels.api as sm
from v4_3_05_train import targets
B=2000
measures=['auc','ap','brier','logloss']
perf=[];contrasts=[];dca=[]
def scores(y,p,W):
 idx=np.argsort(-p);start=np.r_[0,np.where(np.diff(p[idx])!=0)[0]+1]
 z=y[idx];loss=np.stack([(p-y)**2,-np.log(np.where(y,p,1-p)),np.ones(len(p))],1)
 out=[]
 for w in np.array_split(W,20):
  a=np.add.reduceat(w[:,idx]*z,start,axis=1);d=np.add.reduceat(w[:,idx],start,axis=1)
  pos=np.cumsum(a,axis=1);total=np.cumsum(d,axis=1);neg=total-pos
  n=pos[:,-1];m=neg[:,-1]
  auc=1-((neg-.5*(d-a))*a).sum(1)/(n*m)
  ap=(a*pos/np.maximum(1,total)).sum(1)/n
  loss1,loss2,den=(w@loss).T
  out.append(np.stack([auc,ap,loss1/den,loss2/den],1))
 res=np.concatenate(out)
 assert np.isfinite(res).all() and np.allclose(res[0,:2],[roc_auc_score(y,p),average_precision_score(y,p)])
 return res
for db in dbs:
 d=df(db);old=pred(db);tab=pd.read_parquet(P/(db+'_pred.parquet'))
 assert list(tab.index)==list(d.patient_stay_id.astype(str))
 ids=old.site_id if db=='eicu' else d.patient_id
 j,u=pd.factorize(ids);assert j.min()>=0 and len(u)==(127 if db=='eicu' else len(d))
 rng=np.random.default_rng(seed)
 W=np.vstack([np.ones(len(d)),rng.multinomial(len(u),np.repeat(1/len(u),len(u)),B)[:,j]])
 for i,t in enumerate(targets):
  y=d[t].astype(int).values;res={};meta=dict(db=db,outcome=['Hospital','Day 28'][i],n=len(d),events=int(y.sum()))
  data={c[len(t)+1:]:tab[c].values for c in tab if c.startswith(t+'_') and c[len(t)+1:][:2] in ('CB','LR')}
  for k,name in enumerate(['base','enh']):data[f'CB_P_{k}']=old[t+'_tier2_'+name].values
  for key,p in data.items():
   assert p.min()>0 and p.max()<1
   vals=res[key]=scores(y,p,W)
   x=logit(p)
   ci=sm.GLM(y,np.ones((len(y),1)),offset=x,family=sm.families.Binomial()).fit().params[0]
   a,s=sm.GLM(y,sm.add_constant(x),family=sm.families.Binomial()).fit().params
   record={**meta,'model':key,'CITL':ci,'intercept':a,'slope':s,'mean_risk':p.mean()}
   for m,v in zip(measures,vals.T):
    record[m]=v[0];record[m+'_lo'],record[m+'_hi']=np.quantile(v[1:],[.025,.975])
   perf.append(record)
   for ix in range(5,61,5):
    pt=ix/100;util=(y-(1-y)*pt/(1-pt))
    dca.append({**meta,'model':key,'threshold':pt,'net':np.mean(util*(p>=pt)),'all':util.mean()})
  for key in res:
   fam,k,add=key.split('_');refs=[]
   if add=='1':refs.append(key[:-1]+'0')
   if k in ['B','F']:refs.append(fam+'_'+('A' if k=='B' else 'E')+'_'+add)
   for ref in refs:
    diff=res[key]-res[ref];row={**meta,'test':key,'ref':ref}
    for m,v in zip(measures,diff.T):
     row[m]=v[0];row[m+'_lo'],row[m+'_hi']=np.quantile(v[1:],[.025,.975])
    contrasts.append(row)
  log([db,t,len(res)])
for key,rr in [('performance',perf),('contrasts',contrasts),('net_benefit',dca)]:
 out=pd.DataFrame(rr);assert not out.isna().any().any()
 out.to_csv(T/(key+'.csv'),index=False)

