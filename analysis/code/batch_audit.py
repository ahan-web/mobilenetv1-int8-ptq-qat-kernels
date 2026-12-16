from common import *
setup(False)
import numpy as np
import tensorflow as tf
import pickle,time
configure(tf)
PRIOR=BASE/'builtin';xs=[]
for i in range(1,6):
    with (OLD/'inputs'/f'data_batch_{i}').open('rb') as f:d=pickle.load(f,encoding='bytes')
    xs.append(d[b'data'].reshape(-1,3,32,32).transpose(0,2,3,1))
ids=np.load(ROOT/'inputs/all_ids.npy');x=np.concatenate(xs)[ids].astype(np.float32)/127.5-1.;rows=[]
for seed in range(3):
 for role in ['A','B','C','D','E_shadow','E']:
    folder=PRIOR/'outputs'/f's{seed}_{role}';meta=read(folder/'meta.json');it=tf.lite.Interpreter(model_path=str(MAIN/meta['file']),num_threads=8,experimental_preserve_all_tensors=True,experimental_op_resolver_type=tf.lite.experimental.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES)
    it.resize_tensor_input(it.get_input_details()[0]['index'],[128,32,32,3],strict=True);it.allocate_tensors();old={s:np.load(folder/f'{s}.npy',mmap_mode='r') for s in ['fc','gap','pw','prob']};st={s:{'max_abs_difference':0.,'unequal_elements':0,'elements':0,'allclose':True} for s in old}
    for start in range(0,len(x),128):
        im=x[start:start+128]
        if len(im)!=it.get_input_details()[0]['shape'][0]:it.resize_tensor_input(it.get_input_details()[0]['index'],im.shape,strict=True);it.allocate_tensors()
        inp=it.get_input_details()[0]
        if inp['dtype']==np.int8:
            s,z=inp['quantization'];im=np.clip(np.rint(im/s+z),-128,127).astype(np.int8)
        it.set_tensor(inp['index'],im);it.invoke()
        for site in old:
            a=it.get_tensor(meta['sites'][site]['tensor']['index']);b=old[site][start:start+len(im)];v=st[site];v['max_abs_difference']=max(v['max_abs_difference'],float(np.max(abs(a.astype(float)-b.astype(float)))));v['unequal_elements']+=int(np.sum(a!=b));v['elements']+=a.size;v['allclose']&=bool(np.allclose(a,b,atol=1e-4,rtol=1e-5))
    for site,v in st.items():rows.append({'seed':seed,'role':role,'site':site,**v})
    if role in ['B','D','E']:assert all(v['unequal_elements']==0 for v in st.values()),(seed,role,st)
    else:assert all(v['allclose'] for v in st.values()),(seed,role,st)
    status(f'배치 대조: 시드 {seed}, {role}, 내장 커널 128 대 봉인 64 검산 통과.')
put(ROOT/'results/batch_equivalence.json',{'rows':rows,'all_INT8_elements_exact':True,'all_FP32_within_tolerance':True,'inputs':5640,'model_count':18,'test_used':False})
