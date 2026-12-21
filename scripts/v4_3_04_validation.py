from v4_3_00_settings import *
# Check only the harmonized inputs needed by the clinical models.
for b in dbs:
 x=df(b);y=pred(b);h=pd.read_parquet(P/(b+'_history.parquet'))
 assert x.patient_id.is_unique and np.array_equal(x.patient_id,y.patient_id)
 assert list(h.index)==list(x.patient_stay_id.astype(str))
 assert set(restricted if b=='nwicu' else full)<=set(x.columns)
 log([b,'clinical model input checks passed'])
