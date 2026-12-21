"""V4.6 exploratory checks in eICU, same input contract as 47. Private output only."""
from v46 import *
import importlib,argparse
boot=importlib.import_module('48_evaluate')
def main(m,e,folder):
 y,g,_=ref(m,e,42);r=rank_panels(m,y,42)
 cols=sorted(ten+['bicarbonate_min','sodium_min'])
 assert r['SHAP10']==r['EN10']==cols
 p=predict(train(m,y,ten),e,ten);q=predict(train(m,y,cols),e,cols)
 w=boot.weights(e.site_id)
 p0=boot.assess(g,p,w);p1=boot.assess(g,q,w)
 ok=e[ten].notna().all(1).values
 rows=[];rec=[]
 for mask in [ok,~ok]:
  group=mask&(g==1);k=w@(group&(p>.5));den=w@group
  rows.append([int(k[0]),int(den[0])]);rec.append(k/den)
 diff=rec[0]-rec[1]
 stats=dict(expanded=boot.point({},p1),difference=boot.point({},p1-p0),
            correct_and_total=rows,recall_difference=[diff[0],*np.percentile(diff[1:],[2.5,97.5])])
 (folder/'sensitivity.json').write_text(json.dumps(stats,indent=2,allow_nan=False))
if __name__=='__main__':
 a=argparse.ArgumentParser(description=__doc__)
 for k in ('mimiciv','eicu'):a.add_argument(k)
 a.add_argument('out',type=Path);x=a.parse_args()
 main(load(x.mimiciv),load(x.eicu),x.out)

