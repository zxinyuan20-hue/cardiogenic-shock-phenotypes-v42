"""Paired evaluation and restricted prognosis from 47_stability.py. Fixed seeds 42 and 44044.
Use exactly the same harmonized cohorts and row order. All outputs are private."""
from v46 import *
from v4_2_core import OUTCOMES
import itertools,argparse
from threadpoolctl import threadpool_limits
def main(m,e,n,folder):
 a=np.load(folder/'private_runs.npz');g=a['reference'][0];p=a['external'][0];oof=a['oof'];labels=a['truth']
 assert len(g)==len(e) and len(e)+len(n)==len(p) and oof.shape==(5,len(m),4)
 names=list(C);ext=pd.concat([e,n],ignore_index=True)
 W=[weights(e.site_id),weights(n.patient_id)]
 z={k:assess(g,p[:len(e),i],W[0]) for i,k in enumerate(names)}
 pair=[(i,j) for i,j in itertools.combinations(names,2)]
 d=np.stack([z[j]-z[i] for i,j in pair],1)
 both=d[:,:,[4,2]];sd=both[1:].std(0,ddof=1)
 q=np.quantile(np.abs((both[1:]-both[0])/sd).max(axis=(1,2)),.95)
 rows=[]
 for h,(i,j) in enumerate(pair):
  row=point(dict(test=j,ref=i),d[:,h])
  for b,l in enumerate(['f1','brier']):
   row[l+'_joint_lo']=both[0,h,b]-q*sd[h,b];row[l+'_joint_hi']=both[0,h,b]+q*sd[h,b]
  rows.append(row)
 pd.DataFrame(rows).to_csv(folder/'paired.csv',index=False)
 rows=[]
 for i,k in enumerate(names):
  row=point(dict(model=k),z[k]);row['cv']=np.mean([f1_score(t,s[:,i]>.5,average='macro') for t,s in zip(labels,oof)])
  frac=(a['external'][26:,:len(e),i]>.5).sum(0)
  row['disagreement']=np.mean(frac*(100-frac)/4950);rows.append(row)
 pd.DataFrame(rows).to_csv(folder/'agreement.csv',index=False)
 x=m[pool+['sex_male']].astype(float).values;xp=ext[pool+['sex_male']].astype(float).values
 changes=[]
 for target,_ in OUTCOMES:
  y=m[target].astype(int).values
  base=make_cb_prog(42).fit(x,y).predict_proba(xp)[:,1]
  for i,k in enumerate(names):
   u=oof[0,:,i];s=p[:,i]
   aug=make_cb_prog(42).fit(np.column_stack([x,1-u,u]),y).predict_proba(np.column_stack([xp,1-s,s]))[:,1]
   for j,(db,w,block,ix) in enumerate([('eicu',W[0],e,slice(None,len(e))),('nwicu',W[1],n,slice(len(e),None))]):
    t=block[target].astype(int).values
    changes.append(point(dict(db=db,target=target,test=k,ref='baseline'),scores(t,aug[ix],w)-scores(t,base[ix],w)))
 pd.DataFrame(changes).to_csv(folder/'restricted.csv',index=False)

B=2000
def weights(ids):
 j,u=pd.factorize(ids);assert j.min()>=0
 return np.vstack([np.ones(len(ids)),np.random.default_rng(44044).multinomial(len(u),np.repeat(1/len(u),len(u)),B)[:,j]])
def scores(y,p,W):
 idx=np.argsort(-p);start=np.r_[0,np.where(np.diff(p[idx])!=0)[0]+1]
 z=y[idx];loss=np.stack([(p-y)**2,-np.log(np.where(y,p,1-p)),np.ones(len(p))],1)
 out=[]
 for w in np.array_split(W,12):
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

def assess(y,s,W):
 assert np.all((s>0)&(s<1));v=scores(y,s,W);g=(s>.5).astype(int)
 tp,fn,fp,tn=(W@np.stack([y*g,y*(1-g),(1-y)*g,(1-y)*(1-g)],1)).T
 den=2*tp+fn+fp
 z=np.column_stack([v,tp/den+tn/(2*tn+fn+fp),tp/(tp+fn),tp/np.maximum(tp+fp,1),tn/(tn+fp)])
 assert abs(z[0,4]-f1_score(y,g,average='macro'))<1e-10
 return z
def point(d,z):
 for j,k in enumerate(['auc','ap','brier','logloss','f1','recall','ppv','specificity']):
  if j>=z.shape[1]:break
  d[k]=z[0,j];d[k+'_lo'],d[k+'_hi']=np.percentile(z[1:,j],[2.5,97.5])
 return d

if __name__=='__main__':
 a=argparse.ArgumentParser(description=__doc__)
 for k in ('mimiciv','eicu','nwicu'):a.add_argument(k)
 a.add_argument('out',type=Path);x=a.parse_args()
 with threadpool_limits(1):main(load(x.mimiciv),load(x.eicu),load(x.nwicu),x.out)
