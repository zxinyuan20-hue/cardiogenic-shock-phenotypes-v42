from v4_3_00_settings import *

import v4_2_39_diagnosis_source_audit as s
s.OUT=A
for b in dbs:
 d=df(b);d.index=d.patient_stay_id.astype(str);c=s.conn('eicu' if b=='eicu' else 'mimiciv')
 try:res,h=s.eicu(d,c) if b=='eicu' else s.hospital(b,d,c)
 finally:c.rollback();c.close()
 assert len(h)==len(d)
 assert h.index.equals(d.index)
 save(A/(b+'.json'),res)
 h.astype('int8').to_parquet(P/(b+'_history.parquet'))
 if b!='nwicu':s.effect(b,d,h)
 log([b,res['n'],h.sum().to_dict()])

