from common import *
import argparse,time,pickle
p=argparse.ArgumentParser();p.add_argument('mode',choices=['historical','probe','collect']);args=p.parse_args()
setup(False)
import numpy as np
import tensorflow as tf
configure(tf)
sys.path.insert(0,str(MAIN/'code'))
from diagnostic_helpers import graph_outputs
from tensorflow.lite.python import schema_py_generated as sc
PRIOR=BASE/'builtin';KEYS={'pw':'CONV_2D/14/0','gap':'MEAN/1/0','fc':'FULLY_CONNECTED/1/0','prob':'SOFTMAX/1/0'}
selected=read(MAIN/'results/selected_models.json')
def modelrow(seed,role):return next(r for r in selected if r['training_seed']==seed and r['role']==role and r['sampling_seed'] in [None,0])
def data():
    xs=[];ys=[]
    for i in range(1,6):
        with (OLD/'inputs'/f'data_batch_{i}').open('rb') as f:d=pickle.load(f,encoding='bytes')
        xs.append(d[b'data'].reshape(-1,3,32,32).transpose(0,2,3,1));ys.extend(d[b'labels'])
    ids=np.load(ROOT/'inputs/all_ids.npy');y=np.asarray(ys)[ids];assert np.array_equal(y,np.load(ROOT/'inputs/labels.npy'))
    return np.concatenate(xs)[ids].astype(np.float32)/127.5-1.,y
def make(path,batch,preserve=False,content=None):
    kw={'model_content':content} if content else {'model_path':str(path)}
    it=tf.lite.Interpreter(**kw,num_threads=8,experimental_preserve_all_tensors=preserve)
    it.resize_tensor_input(it.get_input_details()[0]['index'],[batch,32,32,3],strict=True);it.allocate_tensors();return it
def feed(it,x):
    d=it.get_input_details()[0]
    if d['dtype']==np.int8:
        s,z=d['quantization'];x=np.clip(np.rint(x/s+z),-128,127).astype(np.int8)
    it.set_tensor(d['index'],x);it.invoke();return it.get_tensor(it.get_output_details()[0]['index'])
def graphmeta(path):
    graph={r['key']:r for r in graph_outputs(path)};return {k:graph[v] for k,v in KEYS.items()}
def ops(it):
    raw=it._get_ops_details()
    return [{'name':op['op_name'],'index':int(op['index']),'inputs':[int(x) for x in op['inputs']],'outputs':[int(x) for x in op['outputs']]} for op in raw]
def count(it):return sum(op['op_name']=='DELEGATE' for op in it._get_ops_details())
def historical(x,y):
    rows=[]
    for seed in range(3):
      for role in ['A','B','C','D','E_shadow','E']:
        r=modelrow(seed,role);path=MAIN/r['file'];assert sha(path)==r['sha256'];it=make(path,128);vals=[];t=time.perf_counter()
        for i in range(640,5640,128):
            batch=x[i:min(i+128,5640)]
            if len(batch)!=it.get_input_details()[0]['shape'][0]:it.resize_tensor_input(it.get_input_details()[0]['index'],batch.shape,strict=True);it.allocate_tensors()
            vals.append(feed(it,batch))
        vals=np.concatenate(vals);saved=np.load(MAIN/r['predictions_file']);pred=vals.argmax(1);assert np.array_equal(saved['ids'],np.load(ROOT/'inputs/validation5000.npy'))
        row={'seed':seed,'role':role,'delegate_count':count(it),'saved_prediction_mismatch':int((pred!=saved['predictions']).sum()),'accuracy_percent':float(100*np.mean(pred==y[640:])),'seconds':time.perf_counter()-t};rows.append(row)
        np.save(ROOT/'results'/f'historical_s{seed}_{role}_prob.npy',vals)
        assert row['delegate_count']>0 and row['saved_prediction_mismatch']==0,row
    put(ROOT/'results/historical_reproduction.json',{'rows':rows,'all_exact_predictions':True,'models':18,'samples':5000,'settings':'default AUTO resolver, preserve=False, num_threads=8, original batch128 and final batch8','test_used':False})
    status('STAGE1_DONE: 18개 실수·정수 모델 모두 저장된 검증 예측 5000장과 장 단위 완전 일치.')
def probe(x):
    rows=[]
    for seed,role in [(0,'A'),(0,'B'),(0,'E_shadow'),(0,'E')]:
        path=MAIN/modelrow(seed,role)['file'];meta=graphmeta(path);normal=make(path,128);plain=feed(normal,x[:128]);p0={'seed':seed,'role':role,'normal_delegates':count(normal)}
        for preserve in [False,True]:
            it=make(path,128,preserve);prob=feed(it,x[:128]);r={**p0,'preserve_all_tensors':preserve,'delegates':count(it),'probability_exact':bool(np.array_equal(plain,prob)),'probability_max_abs':float(np.max(abs(plain.astype(float)-prob.astype(float)))),'tensors':{},'ops':ops(it)}
            for site,m in meta.items():
                try:
                    a=it.get_tensor(m['tensor']['index']);r['tensors'][site]={'readable':True,'shape':list(a.shape),'min':float(a.min()),'max':float(a.max()),'finite':bool(np.isfinite(a).all())}
                    np.save(ROOT/'results'/f'probe_s{seed}_{role}_preserve{preserve}_{site}.npy',a)
                except Exception as ex:r['tensors'][site]={'readable':False,'error':str(ex)}
            rows.append(r)
    put(ROOT/'results/tensor_access_probe.json',{'rows':rows})
    status('XNNPACK 중간 텐서 보존 가능성 시험 완료. 실제 위임·출력 일치를 판정한 뒤 수집한다.')
def collect(x,y):
    config=read(ROOT/'inputs/collection_method.json');assert config['method']=='original_model_preserve_all_tensors'
    for seed in range(3):
      for role in ['A','B','C','D','E_shadow','E']:
        dest=ROOT/'outputs'/f's{seed}_{role}';dest.mkdir(exist_ok=True)
        if (dest/'COMPLETE.json').exists():continue
        rr=modelrow(seed,role);path=MAIN/rr['file'];assert sha(path)==rr['sha256'];meta=graphmeta(path);batch=128;it=make(path,batch,True);normal=make(path,batch,False);assert count(it)>0 and count(normal)>0
        put(dest/'meta.json',{'seed':seed,'role':role,'sites':meta,'file':rr['file'],'model_sha256':sha(path),'batch':batch,'preserve_all_tensors':True,'delegates':count(it),'normal_delegates':count(normal),'ops':ops(it)})
        if role in ['A','C','E_shadow']:
            import shutil
            shutil.copy2(PRIOR/'outputs'/f's{seed}_{role}/suffix.npz',dest/'suffix.npz')
        arrays={}
        for site,m in meta.items():
            f=dest/f'{site}.npy';shape=(5640,*m['tensor']['shape'][1:]);dtype=np.int8 if role in ['B','D','E'] else np.float32
            arrays[site]=np.lib.format.open_memmap(f,mode='r+' if f.exists() else 'w+',dtype=dtype,shape=shape)
        start=read(dest/'progress.json')['next_index'] if (dest/'progress.json').exists() else 0;t=time.perf_counter();maxdiff=0.;mismatches=0;fc_checked=0
        for i in range(start,5640,128):
            im=x[i:min(i+128,5640)]
            if len(im)!=it.get_input_details()[0]['shape'][0]:
                for obj in [it,normal]:obj.resize_tensor_input(obj.get_input_details()[0]['index'],im.shape,strict=True);obj.allocate_tensors()
            p=feed(it,im);pnormal=feed(normal,im);diff=float(np.max(abs(p.astype(float)-pnormal.astype(float))));maxdiff=max(maxdiff,diff);mismatches+=int((p.argmax(1)!=pnormal.argmax(1)).sum())
            assert np.array_equal(p,pnormal),('PRESERVE_CHANGES_OUTPUT',seed,role,i,diff)
            for site,m in meta.items():
                a=it.get_tensor(m['tensor']['index']);assert np.isfinite(a).all();arrays[site][i:i+len(im)]=a
                if site=='fc' and role in ['B','D','E']:
                    rawfc=normal.get_tensor(m['tensor']['index']);assert np.array_equal(rawfc,a),('NORMAL_VS_PRESERVED_LOGITS',seed,role,i);fc_checked+=len(im)
            for a in arrays.values():a.flush()
            put(dest/'progress.json',{'next_index':i+len(im),'total':5640,'updated':now()})
        saved=np.load(ROOT/'results'/f'historical_s{seed}_{role}_prob.npy');assert np.array_equal(arrays['prob'][640:],saved),('COLLECTION_VS_HISTORICAL_OUTPUT',seed,role)
        done={'time':now(),'seconds_this_invocation':time.perf_counter()-t,'samples':5640,'normal_vs_preserved_output_exact':True,'normal_vs_preserved_maxabs':maxdiff,'prediction_mismatch':mismatches,'direct_default_INT8_logit_samples_checked':fc_checked,'files':{site:sha(dest/f'{site}.npy') for site in arrays},'test_used':False}
        put(dest/'COMPLETE.json',done);status(f'XNNPACK 출력 수집: 시드 {seed}, {role}, 정상 출력과 보존 출력 모두 정확히 일치.')
    status('STAGE2_COLLECTION_DONE: 18개 모델 세 지점·최종 출력 수집 완료.')
x,y=data();{'historical':historical,'probe':probe,'collect':collect}[args.mode](x,y) if args.mode in ['historical','collect'] else probe(x)
