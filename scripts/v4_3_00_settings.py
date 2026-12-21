"""V4.3 clinical extension. Run in numerical order. See the clinical extension section of README.md.
Inputs from the frozen local study. No remote writes. Read-only connections via libpq.
Packages pandas numpy psycopg2 pyyaml pyarrow sklearn scipy catboost joblib lifelines statsmodels.
"""
import os,sys,hashlib,json,re,shutil
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];os.chdir(ROOT)
for name in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[name]='1'
import numpy as np,pandas as pd,yaml
R=Path('outputs/v4_3_clinical');A=R/'audit';T=R/'tables';G=R/'figures';P=R/'private';V=Path('outputs/v4_2_closure');U=Path('outputs/Clinical_source_audit_20261221');N=Path('outputs/BMC_MIDM_Clinical_20261221')
for dr in (A,T,G,P,Path('outputs/logs')):dr.mkdir(parents=True,exist_ok=True)
def log(x):
 with (Path('outputs/logs')/(Path(sys.argv[0]).stem+'.log')).open('a',encoding='utf8') as fp:print(x,file=fp)
 print(x,flush=True)
read=lambda p:json.loads(Path(p).read_text(encoding='utf-8-sig'))
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(path,obj):path.write_text(json.dumps(obj,indent=2,ensure_ascii=False,default=lambda x:x.tolist(),allow_nan=False),encoding='utf8')
cfg=yaml.safe_load(Path('config/study_config.yaml').read_text(encoding='utf8'))
seed=int(cfg['study']['random_seed']);np.random.seed(seed)
dbs=['mimiciv','eicu','nwicu']
def df(b):return pd.read_parquet(f'outputs/v3_1_final/data/{b}_v31_primary.parquet')
def pred(b):return pd.read_parquet(V/'predictions'/f'v4_2_GMM_K2_predictions_{b}.parquet')
cl=cfg['v2_full_clustering_features'];pool=cfg['core_lab_features']
full=['age', 'hr_mean', 'sbp_min', 'mbp_min', 'pulse_pressure_mean', 'shock_index_mean', 'resp_rate_mean', 'spo2_min', 'temp_mean', 'wbc_max', 'hemoglobin_min', 'platelets_min', 'creatinine_max', 'bun_max', 'bilirubin_max', 'sodium_min', 'potassium_max', 'chloride_max', 'bicarbonate_min', 'aniongap_std', 'glucose_max', 'calcium_min', 'sex_male', 'hr_range', 'sbp_range', 'mbp_range', 'shock_index_max', 'lactate_max', 'ph_min', 'urineoutput_24h', 'gcs_min', 'n_vasoactive_24h', 'mechvent_24h', 'rrt_24h'];restricted=pool+['sex_male']
if __name__=='__main__':
 files=[f for p in [V,Path('outputs/v4_1_strict'),N/'submission',Path('outputs/v3_1_final/data')] for f in p.rglob('*') if f.is_file()]
 dest=A/'v42_before.json'
 if not dest.exists():save(dest,{x.as_posix():sha(x) for x in files})
 assert all(sha(p)==h for p,h in read(dest).items())
 log(['protected',len(files),seed])

