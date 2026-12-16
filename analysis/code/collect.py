import sys,time,pickle,argparse
from common import *
p=argparse.ArgumentParser();p.add_argument('mode',choices=['smoke','collect','qat']);args=p.parse_args()
setup(args.mode=='qat')
import numpy as np
import tensorflow as tf
configure(tf)
assert tf.__version__=='2.21.0'
sys.path.insert(0,str(MAIN/'code'))
from diagnostic_helpers import graph_outputs
from tensorflow.lite.python import schema_py_generated as sc
assert read(MAIN/'results/selection.json')['selected_epochs']==10, 'This analysis requires the 10-epoch selection.'
selected=read(MAIN/'results/selected_models.json')
KEYS={'pw':'CONV_2D/14/0','gap':'MEAN/1/0','fc':'FULLY_CONNECTED/1/0','prob':'SOFTMAX/1/0'}
REF={'B':'A','D':'C','E':'E_shadow'}
def row(seed,role): return next(r for r in selected if r['training_seed']==seed and r['role']==role and r['sampling_seed'] in [None,0])
def data():
    xs=[];ys=[]
    for i in range(1,6):
        with (OLD/'inputs'/f'data_batch_{i}').open('rb') as f:d=pickle.load(f,encoding='bytes')
        xs.append(d[b'data'].reshape(-1,3,32,32).transpose(0,2,3,1));ys.extend(d[b'labels'])
    tr=np.load(OLD/'inputs/train.npy');va=np.load(OLD/'inputs/validation.npy');diag=np.load(MAIN/'inputs/diagnostic128.npy')
    excluded=set(diag)
    for s in range(3):excluded.update(np.load(MAIN/'inputs'/f'representative_s{s}.npy'))
    eligible=np.array([i for i in sorted(tr) if i not in excluded],dtype=np.int64)
    cal=np.random.default_rng(20261109).permutation(eligible)[:512]
    assert len(set(cal))==512 and not set(cal)&excluded and not set(cal)&set(va)
    ids=np.concatenate([diag,cal,va]);labels=np.asarray(ys,dtype=np.int64)[ids]
    for name,a in [('diagnostic128',diag),('calibration512',cal),('validation5000',va),('all_ids',ids),('labels',labels)]:
        path=ROOT/'inputs'/f'{name}.npy'
        if path.exists(): assert np.array_equal(np.load(path),a)
        else:np.save(path,a)
    if not (ROOT/'inputs/frozen.json').exists():
        rng=np.random.default_rng(20261112);directions=[];alt=(-1.)**np.arange(10)
        while len(directions)<3:
            v=rng.choice([-1,1],10)
            if abs(v.sum())==10 or np.array_equal(v,alt) or np.array_equal(v,-alt):continue
            directions.append(v.tolist())
        put(ROOT/'inputs/frozen.json',{'created':now(),'sample_sizes':[128,512,5000],'calibration_rng':'numpy PCG64 default_rng 20261109, sorted eligible train ids','random_directions':directions,'random_direction_seed':20261112,'bootstrap_seed':20261110,'permutation_seed':20261111,'bootstrap_repeats':2000,'permutation_repeats':10000,'selected_epochs':10,'sampling_seed':0,'models':[row(s,r) for s in range(3) for r in ['A','B','C','D','E_shadow','E']],'test_inference':False})
    return np.concatenate(xs)[ids].astype(np.float32)/127.5-1.,labels
def interpreter(path,batch):
    it=tf.lite.Interpreter(model_path=str(path),num_threads=8,experimental_preserve_all_tensors=True,experimental_op_resolver_type=tf.lite.experimental.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES)
    it.resize_tensor_input(it.get_input_details()[0]['index'],[batch,32,32,3],strict=True);it.allocate_tensors()
    graph={r['key']:r for r in graph_outputs(path)};meta={k:graph[v] for k,v in KEYS.items()}
    return it,meta
def invoke(it,meta,x):
    inp=it.get_input_details()[0]
    if inp['dtype']==np.int8:
        s,z=inp['quantization'];x=np.clip(np.rint(x/s+z),-128,127).astype(np.int8)
    it.set_tensor(inp['index'],x);it.invoke()
    return {k:it.get_tensor(v['tensor']['index']) for k,v in meta.items()}
def suffix(path):
    m=sc.Model.GetRootAsModel(path.read_bytes(),0);g=m.Subgraphs(0)
    for i in range(g.OperatorsLength()):
        op=g.Operators(i);oc=m.OperatorCodes(op.OpcodeIndex())
        if max(oc.BuiltinCode(),oc.DeprecatedBuiltinCode())!=sc.BuiltinOperator.FULLY_CONNECTED:continue
        arrays=[]
        for j in [1,2]:
            t=g.Tensors(op.Inputs(j));assert t.Type()==sc.TensorType.FLOAT32
            arrays.append(np.frombuffer(bytes(m.Buffers(t.Buffer()).DataAsNumpy()),np.float32).reshape(t.ShapeAsNumpy()).copy())
        return arrays
    raise AssertionError('missing classifier')
def deq(a,meta):
    if a.dtype==np.int8:return (a.astype(np.float64)-meta['tensor']['zeros'][0])*meta['tensor']['scales'][0]
    return a.astype(np.float64)
def smoke(x):
    result=[];outs={}
    for role in ['E_shadow','E']:
        path=MAIN/row(0,role)['file'];it,meta=interpreter(path,1)
        single={k:[] for k in KEYS}
        for im in x[:128]:
            a=invoke(it,meta,im[None])
            for k in KEYS:single[k].append(a[k])
        single={k:np.concatenate(v) for k,v in single.items()};it2,meta2=interpreter(path,64)
        batch={k:[] for k in KEYS}
        for start in [0,64]:
            a=invoke(it2,meta2,x[start:start+64])
            for k in KEYS:batch[k].append(a[k])
        batch={k:np.concatenate(v) for k,v in batch.items()}
        for k in KEYS:
            a=deq(single[k],meta[k]);b=deq(batch[k],meta[k]);good=np.allclose(a,b,atol=1e-4,rtol=1e-5)
            result.append({'role':role,'site':k,'batch1_vs64_maxabs':float(np.max(abs(a-b))),'within_replay_tolerance':bool(good),'exact':bool(np.array_equal(single[k],batch[k]))})
        outs[role]=(single,meta)
    f,fm=outs['E_shadow'];q,qm=outs['E'];w,b=suffix(MAIN/row(0,'E_shadow')['file'])
    replay=[]
    for site in ['fc','gap','pw']:
        a=f[site].astype(np.float64);z=a if site=='fc' else (a.mean((1,2)) if site=='pw' else a)@w.astype(np.float64).T+b
        replay.append({'site':site,'maxabs':float(abs(z-f['fc']).max()),'pass':bool(np.allclose(z,f['fc'],atol=1e-4,rtol=1e-5))})
    assert all(v['pass'] for v in replay),replay
    old=list(csv.DictReader((MAIN/'diagnostics/layer_errors.csv').open()))
    diag=[]
    for site in ['fc','gap','pw']:
        a=f[site].astype(np.float64);e=deq(q[site],qm[site])-a;mse=float(np.mean(e*e));sqnr=float(10*np.log10(np.mean(a*a)/mse))
        r=next(r for r in old if r['seed']=='0' and r['sampling_seed']=='0' and r['path']=='E' and r['layer_key']==KEYS[site])
        ok=np.isclose(mse,float(r['MSE']),rtol=1e-9,atol=1e-12);diag.append({'site':site,'MSE':mse,'SQNR_dB':sqnr,'old_MSE':float(r['MSE']),'pass':bool(ok)})
    assert all(r['pass'] for r in diag),diag
    # If batching changes any integer result or exceeds tolerance, preserve original batch-one collection.
    batch=64 if all(r['within_replay_tolerance'] and (r['role']!='E' or r['exact']) for r in result) else 1
    put(ROOT/'results/smoke.json',{'batch_comparison':result,'replay':replay,'old_diagnostic':diag,'collection_batch':batch,'pass':True})
    status('128장 출력 재생·기존 진단 검산 통과. 수집 배치 '+str(batch))
def collect(x):
    batch=read(ROOT/'results/smoke.json')['collection_batch']
    for seed in range(3):
      for role in ['A','B','C','D','E_shadow','E']:
        out=ROOT/'outputs'/f's{seed}_{role}';out.mkdir(exist_ok=True)
        if (out/'COMPLETE.json').exists():continue
        r=row(seed,role);path=MAIN/r['file'];assert sha(path)==r['sha256'];it,meta=interpreter(path,batch)
        put(out/'meta.json',{'seed':seed,'role':role,'sites':meta,'model_sha256':sha(path),'file':r['file'],'batch':batch})
        if role in ['A','C','E_shadow']:
            w,b=suffix(path);np.savez(out/'suffix.npz',W=w,b=b)
        arr={}
        for k,m in meta.items():
            shape=(len(x),*m['tensor']['shape'][1:]);dtype=np.int8 if role in REF else np.float32;f=out/f'{k}.npy'
            arr[k]=np.lib.format.open_memmap(f,mode='r+' if f.exists() else 'w+',dtype=dtype,shape=shape)
        progress=out/'progress.json';start=read(progress)['next_index'] if progress.exists() else 0;t=time.perf_counter()
        for i in range(start,len(x),batch):
            n=min(batch,len(x)-i);im=x[i:i+n]
            if n<batch:im=np.concatenate([im,np.zeros((batch-n,32,32,3),np.float32)])
            a=invoke(it,meta,im)
            for k in arr:arr[k][i:i+n]=a[k][:n]
            if (i//batch)%10==0 or i+n==len(x):
                for v in arr.values():v.flush()
                put(progress,{'next_index':i+n,'total':len(x),'updated':now()})
        elapsed=time.perf_counter()-t
        put(out/'COMPLETE.json',{'time':now(),'seconds_this_invocation':elapsed,'samples':len(x),'test_used':False,'files':{k:sha(out/f'{k}.npy') for k in arr}})
        status(f'출력 수집 완료: 시드 {seed}, {role}, {len(x)}장, {elapsed:.1f}초')
def qat(x):
    import tensorflow_model_optimization as tfmot
    assert tfmot.__version__=='0.8.1' and tf.config.list_physical_devices('GPU')
    spec=read(MAIN/'spec/frozen.json')
    for seed in range(3):
        out=ROOT/'outputs'/f's{seed}_QAT_fake';out.mkdir(exist_ok=True)
        if (out/'COMPLETE.json').exists():continue
        tf.keras.backend.clear_session();tf.keras.utils.set_random_seed(seed)
        basepath=OLD/spec['baseline_reuse'][str(seed)]['model'] if str(seed) in spec['baseline_reuse'] else MAIN/'runs'/f'A_s{seed}/best.keras'
        with tf.device('/GPU:0'):
            base=tf.keras.models.load_model(basepath,compile=False);net=tfmot.quantization.keras.quantize_model(base)
            source=MAIN/'runs/e10'/f's{seed}/qat';variables=read(source/'variables.json');actual=[{'name':w.name,'shape':w.shape.as_list()} for w in net.weights];assert variables==actual
            z=np.load(source/'weights.npz');net.set_weights([z[f'w{i}'] for i in range(len(z.files))])
            before=hashlib.sha256(b''.join(w.numpy().tobytes() for w in net.weights)).hexdigest();assert before==read(source/'complete.json')['weights_sha256']
            weightrows=[];baseweights={v.name:v.numpy() for v in base.weights}
            for layer in net.layers:
                for weight0,quantizer0,variables0 in getattr(layer,'_weight_vars',[]):
                    if weight0.name not in baseweights:continue
                    qa=weight0.numpy().astype(np.float64);ba=baseweights[weight0.name].astype(np.float64)
                    lo=variables0['min_var'].numpy().astype(np.float64);hi=variables0['max_var'].numpy().astype(np.float64)
                    assert np.allclose(lo,-hi),weight0.name
                    scale=hi/127.;assert np.all(scale>0)
                    if scale.ndim:scale=scale.reshape([1]*(qa.ndim-1)+[-1])
                    for label,values in [('baseline_on_QAT_grid',ba),('QAT_on_QAT_grid',qa)]:
                        dist=abs(values/scale-np.rint(values/scale));hist,edges=np.histogram(dist,bins=np.linspace(0,.5,11))
                        weightrows.append({'variable':weight0.name,'comparison':label,'elements':values.size,'mean_nearest_grid_distance':float(dist.mean()),'fraction_distance_ge_0_45':float(np.mean(dist>=.45)),'histogram':hist.tolist(),'edges':edges.tolist(),'grid':'shared saved QAT raw-kernel grid, before BN folding','outside_saved_range_fraction':float(np.mean((values<lo)|(values>hi)))})
            put(out/'weight_rounding.json',{'rows':weightrows,'scope':'Fixed checkpoint distribution; cannot establish temporal oscillation. Baseline and QAT raw kernels compared using same QAT grid.'})
            feature=tf.keras.Model(net.input,[net.get_layer('quant_conv_pw_13_relu').output,net.get_layer('quant_global_average_pooling2d').output,net.output])
            dense=net.get_layer('quant_predictions');weight,quantizer,qvars=dense._weight_vars[0];act=dense._quantize_activations[0]
            @tf.function(jit_compile=False)
            def run(batch):
                pw,gap,prob=feature(batch,training=False)
                kernel=quantizer(weight,False,weights=qvars)
                raw=tf.nn.bias_add(tf.linalg.matmul(gap,kernel),dense.layer.bias)
                fc=act.quantizer(raw,False,weights=act._pre_activation_vars)
                return pw,gap,fc,prob,tf.nn.softmax(fc)
            arr={k:np.lib.format.open_memmap(out/f'{k}.npy',mode='w+',dtype=np.float32,shape=(len(x),*shape)) for k,shape in [('pw',(4,4,512)),('gap',(512,)),('fc',(10,)),('prob',(10,))]}
            t=time.perf_counter();maxprob=0.
            for i in range(0,len(x),64):
                vals=[a.numpy() for a in run(tf.convert_to_tensor(x[i:i+64]))]
                maxprob=max(maxprob,float(abs(vals[3]-vals[4]).max()))
                for k,a in zip(['pw','gap','fc','prob'],vals):arr[k][i:i+len(a)]=a
                put(out/'progress.json',{'next_index':min(i+64,len(x)),'total':len(x),'updated':now()})
            after=hashlib.sha256(b''.join(w.numpy().tobytes() for w in net.weights)).hexdigest();assert before==after,'QAT_VARIABLES_CHANGED'
            assert maxprob<1e-6,('LOGIT_TAP_PROBABILITY_MISMATCH',maxprob)
            for a in arr.values():a.flush()
            put(out/'meta.json',{'role':'QAT_fake','seed':seed,'variables_hash_before':before,'variables_hash_after':after,'training':False,'softmax_reconstruction_max_abs':maxprob,'kernel_device':weight.device,'logit_method':'saved classifier weight quantizer, matmul+bias and pre-activation quantizer; softmax checked against unmodified full model output'})
            put(out/'COMPLETE.json',{'time':now(),'seconds':time.perf_counter()-t,'samples':len(x),'files':{k:sha(out/f'{k}.npy') for k in arr},'test_used':False})
            status(f'QAT 모사 함수 추론 완료: 시드 {seed}, 범위·가중치 불변, {time.perf_counter()-t:.1f}초')
x,y=data()
{'smoke':smoke,'collect':collect,'qat':qat}[args.mode](x)
