from runtime import M,R,setup,configure,guard
setup(False)
import tensorflow as tf
import numpy as np
import csv,json,time
from core import atomic_json as put,sha
from diagnostic_helpers import pair_diagnostics
import data_helpers as data
configure(tf);data.guard=guard
read=lambda p:json.loads(p.read_text());selected=read(M/'results/selected_models.json');ep=read(M/'results/selection.json')['selected_epochs'];out=M/'diagnostics';ids=np.load(M/'inputs/diagnostic128.npy');images,labels,tr,va=data.load_data();assert len(ids)==128 and set(ids)<=set(tr);x=data.normalize(images[ids]);rows=[];missing=[];changes=[];start=time.time()
for seed in [0,1,2]:
 baseline=R/read(M/'spec/frozen.json')['baseline_reuse'][str(seed)]['model'] if seed in [0,1] else M/'runs'/f'A_s{seed}'/'best.keras';base=tf.keras.models.load_model(baseline,compile=False)
 for role,path in [('C',M/'runs'/f'e{ep}'/f's{seed}'/'ordinary/last.keras'),('E_shadow',M/'deployments'/f'e{ep}_s{seed}'/'E_shadow.keras')]:
  net=tf.keras.models.load_model(path,compile=False);mapping={w.name:w for w in net.weights}
  for w in base.weights:
   v=mapping[w.name];assert w.shape==v.shape;a=w.numpy().astype(np.float64);b=v.numpy().astype(np.float64);delta=b-a;norm=float(np.linalg.norm(a.ravel()));changes.append({'seed':seed,'comparison':role+'-A','variable':w.name,'kind':'BN_statistics' if 'moving_mean' in w.name or 'moving_variance' in w.name else 'BN_affine' if '_bn/' in w.name else 'weight_or_bias','elements':a.size,'changed_elements':int(np.count_nonzero(delta)),'max_abs_change':float(np.abs(delta).max()),'L2_change':float(np.linalg.norm(delta.ravel())),'relative_L2_change':float(np.linalg.norm(delta.ravel()))/norm if norm else None})
 for qrole,refrole in [('B','A'),('D','C'),('E','E_shadow')]:
  ref=next(r for r in selected if r['role']==refrole and r['training_seed']==seed)
  for sample in [0,1,2]:
   guard();model=next(r for r in selected if r['role']==qrole and r['training_seed']==seed and r['sampling_seed']==sample);got,unmatched=pair_diagnostics(M/ref['file'],M/model['file'],x);rows.extend({'seed':seed,'sampling_seed':sample,'path':qrole,'reference':refrole,**r} for r in got);missing.extend({'seed':seed,'sampling_seed':sample,'path':qrole,**r} for r in unmatched);print('DIAGNOSTIC_PAIR',seed,qrole,sample,'matched',len(got),'missing',len(unmatched),flush=True)
for name,items in [('layer_errors',rows),('weight_BN_changes',changes)]:
 with (out/f'{name}.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(items[0]));w.writeheader();w.writerows(items)
put(out/'unmatched_layers.json',missing);put(out/'COMPLETE.json',{'status':'COMPLETE_WITH_EXPLICIT_PAIRING_LIMITS','selected_epochs':ep,'images':128,'images_sha256':sha(M/'inputs/diagnostic128.npy'),'pairs':27,'layer_rows':len(rows),'unmatched':len(missing),'seconds':time.time()-start,'test_used':False,'endpoint_interpretation':'Boundary occupancy is not clipping proof; natural ReLU zeros can occupy lower endpoint. Reference-outside-range is a separate proxy.','scope':'Self-FP32 vs INT8 converted graph outputs with matching operator sequence, shapes and semantic options; CPU builtin kernels, delegates disabled; no causal decomposition'})
print('DIAGNOSTICS_COMPLETE',flush=True)
