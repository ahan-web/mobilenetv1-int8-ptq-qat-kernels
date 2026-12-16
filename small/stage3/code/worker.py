"""CPU-only stage3 learning/calibration. The official test is absent from this worker."""
import argparse, csv, math, pickle, sys, time
from pathlib import Path
from common import ROOT, STAGE, PROTOCOL, read, write, sha, guard, setup_environment, protected
setup_environment()
sys.path.insert(0, str(ROOT / 'implementation'))
import numpy as np
import tensorflow as tf
import tensorflow_model_optimization as tfmot
import importlib.metadata
from model_data import normalize, prepare_training, dataset
from weights import candidate, weights_hash, assert_original_variables
from design import representative_ids
from integer import inspect_integer

p = argparse.ArgumentParser()
p.add_argument('--task', choices=['prepare','train','deploy','calibration'], required=True)
p.add_argument('--seed', type=int, choices=[0,1,2], default=0)
p.add_argument('--epochs', type=int, choices=[5,20], default=5)
p.add_argument('--role', choices=['ordinary','qat'], default='ordinary')
p.add_argument('--protocol-sha', required=True)
a = p.parse_args()
config = read(PROTOCOL)

def check(): guard(a.protocol_sha)

def configure():
    check()
    for name, version in [('tensorflow','2.14.1'),('keras','2.14.0'),('tensorflow-model-optimization','0.7.5'),('numpy','1.26.4')]:
        assert importlib.metadata.version(name) == version
    tf.config.threading.set_intra_op_parallelism_threads(8)
    tf.config.threading.set_inter_op_parallelism_threads(2)
    assert not tf.config.list_physical_devices('GPU')
    tf.config.experimental.enable_op_determinism()
    tf.config.experimental.enable_tensor_float_32_execution(False)
    tf.keras.mixed_precision.set_global_policy('float32')
    tf.keras.utils.set_random_seed(a.seed)

def load_training_data():
    images, labels = [], []
    root = ROOT.parent / 'inputs'
    for i in range(1,6):
        check()
        with (root / f'data_batch_{i}').open('rb') as f: b = pickle.load(f, encoding='bytes')
        images.append(b[b'data'].reshape(-1,3,32,32).transpose(0,2,3,1))
        labels.extend(b[b'labels'])
    return np.concatenate(images), np.asarray(labels, dtype=np.int64)

def ids(name): return np.load(protected(ROOT / f'stage1/inputs/{name}.npy'), allow_pickle=False)
def base_path(): return protected(ROOT / f'stage1/t{a.seed}/baseline/last.keras')
def run_folder(): return STAGE / f'sensitivity/e{a.epochs}/t{a.seed}'

def prepare():
    root=ROOT/'stage1'
    write(STAGE/'spec/official_inputs.json',{'stage1_files':{str(p.relative_to(root)):sha(p) for p in root.rglob('*') if p.is_file() and 'runtime' not in p.parts}})
    dest = STAGE / 'inputs'; dest.mkdir(exist_ok=False)
    images, labels = load_training_data(); train = ids('train'); val = ids('validation')
    assert len(train)==45000 and len(val)==5000 and not set(train)&set(val)
    rows = []
    for c in config['calibration_conditions']:
        for sampling in [0,1,2]:
            representative = representative_ids(train, labels, sampling, c['balanced'])[:c['N']]
            assert len(set(representative))==c['N'] and set(representative)<=set(train)
            if c['balanced']:
                counts=np.bincount(labels[representative], minlength=10); assert max(counts)-min(counts)<=1
            if c['id']=='random_n512_channel':
                assert np.array_equal(representative, np.load(protected(ROOT/f'stage1/inputs/representative_s{sampling}_n512.npy')))
            path=dest/f"{c['id']}_s{sampling}.npy";np.save(path,representative)
            rows.append({'condition':c['id'],'sampling_seed':sampling,'N':c['N'],'file':str(path.relative_to(ROOT)),'sha256':sha(path),'class_counts':np.bincount(labels[representative],minlength=10).tolist()})
    excluded=set().union(*(set(np.load(ROOT/r['file'])) for r in rows))
    diagnostic=np.array([i for i in sorted(train) if i not in excluded][:128]);assert len(diagnostic)==128
    np.save(dest/'diagnostic_ids.npy',diagnostic)
    write(dest/'manifest.json',{'status':'COMPLETE','rows':rows,'diagnostic_sha256':sha(dest/'diagnostic_ids.npy'),'official_test_accessed':False})

class Ledger(tf.keras.callbacks.Callback):
    def __init__(self, folder): super().__init__();self.folder=folder;self.rows=[]
    def on_epoch_begin(self, epoch, logs=None):
        check();self.start=time.perf_counter();self.validation=0.;self.lr=float(tf.keras.backend.get_value(self.model.optimizer.learning_rate))
    def on_test_begin(self, logs=None): self.vstart=time.perf_counter()
    def on_test_end(self, logs=None): self.validation+=time.perf_counter()-self.vstart
    def on_train_batch_end(self,batch,logs=None):
        check()
        if logs and any(not math.isfinite(float(x)) for x in logs.values()):raise RuntimeError('NONFINITE_BATCH_METRIC')
    def on_epoch_end(self, epoch, logs=None):
        check();wall=time.perf_counter()-self.start
        row={'epoch':epoch+1,**{k:float(logs[k]) for k in ['loss','accuracy','val_loss','val_accuracy']},'learning_rate_used':self.lr,'optimizer_updates':int(self.model.optimizer.iterations.numpy()),'epoch_wall_seconds':wall,'validation_seconds':self.validation,'train_input_seconds':max(0.,wall-self.validation)}
        assert all(math.isfinite(v) for v in row.values())
        assert math.isclose(self.lr,1e-5,rel_tol=1e-5) and row['optimizer_updates']==352*(epoch+1)
        self.rows.append(row)
        with (self.folder/'history.csv').open('a',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(row))
            if epoch==0:w.writeheader()
            w.writerow(row)
        write(self.folder/'progress.json',{'task':'train','seed':a.seed,'role':a.role,'epoch':epoch+1,'expected_epochs':a.epochs,'metrics':row,'at_unix':time.time()})
        print('EPOCH',a.seed,a.role,epoch+1,logs['val_accuracy'],flush=True)
    def on_train_end(self,logs=None):
        assert len(self.rows)==a.epochs and int(self.model.optimizer.iterations)==a.epochs*352
        path=self.folder/('last.weights.h5' if a.role=='qat' else 'last.keras')
        if a.role=='qat':self.model.save_weights(path)
        else:self.model.save(path)
        write(self.folder/'fixed_budget_complete.json',{'epochs':a.epochs,'updates':a.epochs*352,'report_model':path.name,'report_model_sha256':sha(path),'history_sha256':sha(self.folder/'history.csv'),'model_selection':'last_epoch','device':'CPU'})

def train():
    folder=run_folder()/a.role;folder.mkdir(parents=True,exist_ok=False)
    images,labels=load_training_data();train=ids('train');val=ids('validation')
    begin=time.perf_counter();orders,params,evidence=prepare_training(folder,train,a.seed,a.epochs,1)
    write(folder/'orders_augmentation.json',{'epochs':evidence,'preparation_seconds':time.perf_counter()-begin})
    old=read(ROOT/f'stage1/t{a.seed}/{a.role}/orders_augmentation.json')['epochs']
    assert evidence[:min(10,a.epochs)]==old[:min(10,a.epochs)]
    with tf.device('/CPU:0'):
        base=tf.keras.models.load_model(base_path(),compile=False)
        net=candidate(base,'C' if a.role=='ordinary' else 'E',learning_rate=1e-5)
        assert_original_variables(base,net)
        write(folder/'origin.json',{'A_last_sha256':sha(base_path()),'initial_original_variables':len(base.weights),'optimizer_initial_updates':int(net.optimizer.iterations),'device':'CPU'})
        ledger=Ledger(folder)
        net.fit(dataset(images,labels,orders,params,True),epochs=a.epochs,steps_per_epoch=352,validation_data=(normalize(images[val]),labels[val]),validation_batch_size=128,verbose=0,callbacks=[ledger])
        check();scores=net.predict(normalize(images[val]),batch_size=128,verbose=0);assert np.isfinite(scores).all()
        predictions=scores.argmax(axis=1);accuracy=float(np.mean(predictions==labels[val]));assert abs(accuracy-ledger.rows[-1]['val_accuracy'])<1e-6
        np.savez_compressed(folder/'native_predictions.npz',image_ids=val,labels=labels[val],predictions=predictions,scores=scores)
        write(folder/'report.json',{'status':'COMPLETE','seed':a.seed,'role':a.role,'epochs':a.epochs,'updates':a.epochs*352,'native_validation_accuracy':accuracy,'model_weights_sha256':weights_hash(net),'device':'CPU','test_used':False})

def convert(net,path,reps=None,per_tensor=False):
    check();begin=time.perf_counter();converter=tf.lite.TFLiteConverter.from_keras_model(net);calls={'invocations':0,'samples':0}
    if reps is not None:
        def representative():
            calls['invocations']+=1
            for image in reps: check();calls['samples']+=1;yield [image[None]]
        converter.optimizations=[tf.lite.Optimize.DEFAULT];converter.representative_dataset=representative
        converter.target_spec.supported_ops=[tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
        converter.inference_input_type=tf.int8;converter.inference_output_type=tf.int8
        if per_tensor:converter._experimental_disable_per_channel=True
    assert not path.exists();path.write_bytes(converter.convert());elapsed=time.perf_counter()-begin
    if reps is not None:
        _,inspection=inspect_integer(path)
        if per_tensor:
            assert all(len(t['scale'])<=1 for t in inspection['tensors'])
    return {'conversion_seconds':elapsed,'representative_callback':calls,'file_bytes':path.stat().st_size,'sha256':sha(path)}

def evaluate(path,x,y,image_ids,prediction_path):
    interpreter=tf.lite.Interpreter(model_path=str(path),num_threads=8);pred=[];last=None;begin=time.perf_counter()
    for start in range(0,len(y),128):
        check();batch=x[start:start+128]
        if len(batch)!=last:
            interpreter.resize_tensor_input(interpreter.get_input_details()[0]['index'],batch.shape,strict=True);interpreter.allocate_tensors()
            inp=interpreter.get_input_details()[0];output=interpreter.get_output_details()[0];last=len(batch)
        if inp['dtype']==np.int8:
            scale,zero=inp['quantization'];assert scale>0;batch=np.clip(np.rint(batch/scale+zero),-128,127).astype(np.int8)
        interpreter.set_tensor(inp['index'],batch);interpreter.invoke();scores=interpreter.get_tensor(output['index']);assert np.isfinite(scores).all();pred.extend(scores.argmax(axis=1))
    pred=np.asarray(pred,dtype=np.int64);assert not prediction_path.exists()
    np.savez_compressed(prediction_path,image_ids=image_ids,labels=y,predictions=pred,correct=pred==y)
    return {'samples':len(y),'correct':int(np.sum(pred==y)),'accuracy':float(np.mean(pred==y)),'evaluation_seconds':time.perf_counter()-begin,'predictions_file':str(prediction_path.relative_to(ROOT))}

def deployment_row(role,net,path,images,labels,val,sampling=None,condition=None,epochs=None):
    reps=None
    if condition:
        rid=np.load(STAGE/f"inputs/{condition['id']}_s{sampling}.npy",allow_pickle=False);reps=normalize(images[rid])
    meta=convert(net,path,reps,bool(condition and condition['per_tensor']))
    ev=evaluate(path,normalize(images[val]),labels[val],val,path.with_suffix('.predictions.npz'))
    return {'role':role,'training_seed':a.seed,'sampling_seed':sampling,'additional_epochs':epochs,'condition':condition['id'] if condition else None,'format':'INT8' if condition else 'FP32','file':str(path.relative_to(ROOT)),**meta,**ev,'reused':False}

def deploy():
    folder=run_folder()/'deployment';folder.mkdir(exist_ok=False);images,labels=load_training_data();val=ids('validation')
    base=tf.keras.models.load_model(base_path(),compile=False)
    ordinary=tf.keras.models.load_model(run_folder()/'ordinary/last.keras',compile=False)
    qat=candidate(base,'E',learning_rate=1e-5);qat.load_weights(run_folder()/'qat/last.weights.h5')
    assert weights_hash(qat)==read(run_folder()/'qat/report.json')['model_weights_sha256']
    shadow=tf.keras.models.clone_model(base);values=[]
    for w in base.weights:
        matches=[v for v in qat.weights if v.name==w.name and v.shape==w.shape];assert len(matches)==1;values.append(matches[0].numpy())
    shadow.set_weights(values);rows=[]
    for role,net in [('C',ordinary),('E_shadow',shadow)]:rows.append(deployment_row(role,net,folder/f'{role}_fp32.tflite',images,labels,val,epochs=a.epochs))
    condition=next(c for c in config['calibration_conditions'] if c['id']=='random_n512_channel')
    for sampling in [0,1,2]:
        for role,net in [('D',ordinary),('E',qat)]:rows.append(deployment_row(role,net,folder/f'{role}_s{sampling}_n512.tflite',images,labels,val,sampling,condition,a.epochs))
        write(folder/'progress.json',{'rows_completed':len(rows),'at_unix':time.time()})
    write(folder/'report.json',{'status':'COMPLETE','rows':rows,'test_used':False})

def calibration():
    folder=STAGE/f'calibration/t{a.seed}';folder.mkdir(parents=True,exist_ok=False)
    images,labels=load_training_data();val=ids('validation');old=read(ROOT/f'stage1/t{a.seed}/deployment/report.json')['rows'];rows=[]
    for role,model in [('B',base_path()),('D',protected(ROOT/f'stage1/t{a.seed}/ordinary/last.keras'))]:
        net=tf.keras.models.load_model(model,compile=False)
        for condition in config['calibration_conditions']:
            for sampling in [0,1,2]:
                if condition['id']=='random_n512_channel':
                    row=next(x for x in old if x['role']==role and x['sampling_seed']==sampling)
                    protected(ROOT/row['file']);rows.append({**row,'condition':condition['id'],'additional_epochs':10 if role=='D' else 0,'predictions_file':str(Path(row['file']).with_suffix('.predictions.npz')),'reused':True})
                else:
                    path=folder/f"{role}_{condition['id']}_s{sampling}.tflite"
                    rows.append(deployment_row(role,net,path,images,labels,val,sampling,condition,10 if role=='D' else 0))
                write(folder/'progress.json',{'role':role,'condition':condition['id'],'sampling_seed':sampling,'rows_completed':len(rows),'at_unix':time.time()})
    assert len(rows)==36
    write(folder/'report.json',{'status':'COMPLETE','rows':rows,'test_used':False})

configure()
{'prepare':prepare,'train':train,'deploy':deploy,'calibration':calibration}[a.task]()
print('WORKER_COMPLETE',a.task,a.seed,a.epochs,a.role,flush=True)
