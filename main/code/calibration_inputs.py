from runtime import M,R,setup,configure,guard
setup(False)
import tensorflow as tf
import numpy as np
import json
import data_helpers as data
from core import atomic_json as put,sha
configure(tf);data.guard=guard
images,labels,tr,va=data.load_data();out=M/'calibration/inputs';rows=[];allids=set()
for sampling in [0,1,2]:
 order=np.random.default_rng(sampling).permutation(tr)
 for n in [128,256,512,1024,2048]:
  ids=order[:n];p=out/f'random_n{n}_s{sampling}.npy';np.save(p,ids);allids.update(ids)
  if n==512:assert np.array_equal(ids,np.load(M/'inputs'/f'representative_s{sampling}.npy'))
  rows.append({'condition':f'random_n{n}','sampling_seed':sampling,'N':n,'file':str(p.relative_to(M)),'sha256':sha(p),'class_counts':np.bincount(labels[ids],minlength=10).tolist()})
 rng=np.random.default_rng(sampling);queues=[list(rng.permutation(tr[labels[tr]==c])) for c in range(10)];classes=rng.permutation(10);chosen=[]
 while len(chosen)<512:
  for c in classes:
   if queues[c]:chosen.append(queues[c].pop())
   if len(chosen)==512:break
 ids=np.asarray(chosen,dtype=np.int64);counts=np.bincount(labels[ids],minlength=10);assert counts.max()-counts.min()<=1;allids.update(ids);p=out/f'balanced_n512_s{sampling}.npy';np.save(p,ids);rows.append({'condition':'balanced_n512','sampling_seed':sampling,'N':512,'file':str(p.relative_to(M)),'sha256':sha(p),'class_counts':counts.tolist()})
diagnostic=np.array([i for i in sorted(tr) if i not in allids][:128]);assert len(diagnostic)==128 and not set(diagnostic)&allids;np.save(out/'diagnostic128.npy',diagnostic)
put(out/'manifest.json',{'rows':rows,'diagnostic128_sha256':sha(out/'diagnostic128.npy'),'diagnostic_excludes_all_prespecified_calibration_sets':True,'diagnostic_class_counts':np.bincount(labels[diagnostic],minlength=10).tolist(),'diagnostic_source':'separate128training IDs for sensitivity; original main diagnostic IDs unchanged','test_used':False})
print('CALIBRATION_INPUTS_READY',len(rows),flush=True)
