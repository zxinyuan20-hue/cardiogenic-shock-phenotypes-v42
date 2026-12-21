"""Fit locally and export a restricted CS46 JSON to a private directory outside this checkout.
Input: harmonized development Parquet. Optional eICU and NWICU Parquets. Seed 42.
"""
import argparse
from v46 import *
def run(m,e,n,out):
 y,g,_=ref(m,e if e is not None else m,42)
 results={}
 for k,c in C.items():
  fit=train(m,y,c)
  if k=='10':export(fit,out/'cs46.local.json')
  if e is not None:
   p=predict(fit,e,c)
   results[k]=dict(f1=f1_score(g,p>.5,average='macro'),auc=roc_auc_score(g,p),brier=np.mean((g-p)**2),tp=int(sum((g==1)&(p>.5))),fp=int(sum((g==0)&(p>.5))),complete=int(e[c].notna().all(1).sum()))
   if n is not None:
    q=predict(fit,n,c)
    results[k].update(nwicu_complete=int(n[c].notna().all(1).sum()),nwicu_g2=int(sum(q>.5)))
 (out/'evaluation.json').write_text(json.dumps(results,indent=2))
if __name__=='__main__':
 a=argparse.ArgumentParser(description=__doc__)
 a.add_argument('mimiciv');a.add_argument('private',type=Path);a.add_argument('--eicu');a.add_argument('--nwicu')
 x=a.parse_args()
 if x.private.resolve().is_relative_to(ROOT):a.error('Use a new access-controlled directory outside this checkout')
 x.private.mkdir(parents=True,exist_ok=False)
 run(load(x.mimiciv),load(x.eicu) if x.eicu else None,load(x.nwicu) if x.nwicu else None,x.private)
 print('Local fit complete. Keep the entire output directory private.')

