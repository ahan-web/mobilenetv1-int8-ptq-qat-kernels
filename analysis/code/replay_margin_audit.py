from common import *
setup(False)
from analysis_lib import *
rows=[]
for seed in range(3):
 for role,ref in REF.items():
  w,b=suffix(seed,ref)
  for split in SPLITS:
   z0=load(seed,ref,'fc',split);gam=margin(z0)
   for site in SITES:
    a=load(seed,ref,site,split);zr=replay(a,site,w,b);difference=zr-z0
    rows.append({'seed':seed,'role':role,'split':split,'site':site,'max_abs_logit_difference':float(abs(difference).max()),'minimum_baseline_margin':float(gam.min()),'baseline_margin_at_most_1e_6_count':int((gam<=1e-6).sum()),'replay_prediction_disagreements':int((zr.argmax(1)!=z0.argmax(1)).sum()),'pass':bool(np.allclose(zr,z0,atol=1e-4,rtol=1e-5))})
assert all(r['pass'] for r in rows)
csvout(ROOT/'results/replay_margin_audit.csv',rows)
put(ROOT/'results/replay_margin_audit.json',{'checks':len(rows),'all_within_prespecified_tolerance':True,'prediction_disagreements':sum(r['replay_prediction_disagreements'] for r in rows),'maximum_logit_replay_error':max(r['max_abs_logit_difference'] for r in rows),'new_model_inference':False})
status('재생 오차와 실제 마진의 추가 대조 완료.')
