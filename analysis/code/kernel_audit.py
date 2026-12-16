from common import *
setup(False)
import numpy as np
import tensorflow as tf
import pickle,time
configure(tf)
xs=[]
for i in range(1,6):
    with (OLD/'inputs'/f'data_batch_{i}').open('rb') as f:d=pickle.load(f,encoding='bytes')
    xs.append(d[b'data'].reshape(-1,3,32,32).transpose(0,2,3,1))
ids=np.load(ROOT/'inputs/validation5000.npy');x=np.concatenate(xs)[ids].astype(np.float32)/127.5-1.
selected=read(MAIN/'results/selected_models.json');rows=[];saved_outputs={}
for seed in range(3):
  for role in ['B','D','E']:
    r=next(r for r in selected if r['training_seed']==seed and r['role']==role and r['sampling_seed']==0);old=np.load(MAIN/r['predictions_file'])['predictions'];diag=np.load(ROOT/'outputs'/f's{seed}_{role}/prob.npy',mmap_mode='r')[640:].argmax(1)
    for mode in ['original_default_batch128','builtin_batch128']:
        kwargs={} if mode.startswith('original') else {'experimental_op_resolver_type':tf.lite.experimental.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES}
        it=tf.lite.Interpreter(model_path=str(MAIN/r['file']),num_threads=8,**kwargs);previous=None;pred=[];t=time.perf_counter()
        for start in range(0,len(x),128):
            batch=x[start:start+128]
            if previous!=len(batch):it.resize_tensor_input(it.get_input_details()[0]['index'],batch.shape,strict=True);it.allocate_tensors();inp=it.get_input_details()[0];out=it.get_output_details()[0];previous=len(batch)
            s,z=inp['quantization'];it.set_tensor(inp['index'],np.clip(np.rint(batch/s+z),-128,127).astype(np.int8));it.invoke();pred.extend(it.get_tensor(out['index']).argmax(1))
        pred=np.array(pred);saved_outputs[f'{seed}_{role}_{mode}']=pred
        rows.append({'seed':seed,'role':role,'mode':mode,'vs_original_saved_disagreements':int((pred!=old).sum()),'vs_new_diagnostic_disagreements':int((pred!=diag).sum()),'delegate_operator_count':sum(op['op_name']=='DELEGATE' for op in it._get_ops_details()),'seconds':time.perf_counter()-t})
np.savez_compressed(ROOT/'results/kernel_audit_predictions.npz',**saved_outputs)
put(ROOT/'results/kernel_audit.json',{'rows':rows,'test_used':False,'purpose':'Controlled validation-only reproduction of the existing prediction differences; no model or setting selected from accuracy.'})
status('기존 예측과 진단 커널의 차이 대조 완료.')
