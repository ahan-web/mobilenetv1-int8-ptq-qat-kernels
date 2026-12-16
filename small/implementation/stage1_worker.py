import os,argparse,time,json,pickle,math,csv,hashlib,importlib.metadata
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser();p.add_argument('--task',choices=['prepare','baseline','ordinary','qat','deploy'],required=True);p.add_argument('--mode',choices=['connection','stage1'],required=True);p.add_argument('--seed',type=int,choices=[0,1,2],default=0);p.add_argument('--out',required=True);a=p.parse_args()
out=Path(a.out).resolve();assert out.is_relative_to(ROOT)
os.environ['CUDA_VISIBLE_DEVICES']='0' if a.task=='baseline' else '-1';os.environ['TF_DETERMINISTIC_OPS']='1'
os.environ['PYTHONDONTWRITEBYTECODE']='1'
for k,d in [('TMPDIR','tmp'),('CUDA_CACHE_PATH','cuda_cache'),('XDG_CACHE_HOME','cache'),('MPLCONFIGDIR','mpl_cache'),('KERAS_HOME','keras_home')]:
 q=ROOT/'stage1/runtime'/d;q.mkdir(parents=True,exist_ok=True);os.environ[k]=str(q)
import numpy as np
import tensorflow as tf
import tensorflow_model_optimization as tfmot
from core import sha,atomic_json,safe_output
from training_plan import learning_rate,contract
from protocol import EpochLedger
from model_data import normalize,prepare_training,dataset
from weights import candidate,weights_hash,assert_original_variables
from integer import inspect_integer
from design import representative_ids
SPEC_PATH=ROOT/'spec/final_frozen.yaml'

spec_sha=sha(SPEC_PATH)
def guard():
 if sha(SPEC_PATH)!=spec_sha:raise RuntimeError('FROZEN_SPEC_CHANGED_DURING_EXECUTION')

def configure():
 guard()
 for n,v in [('tensorflow','2.14.1'),('keras','2.14.0'),('tensorflow-model-optimization','0.7.5'),('numpy','1.26.4')]:assert importlib.metadata.version(n)==v,(n,v)
 tf.config.threading.set_intra_op_parallelism_threads(8);tf.config.threading.set_inter_op_parallelism_threads(2)
 dev=tf.config.list_physical_devices('GPU')
 for d in dev:tf.config.experimental.set_memory_growth(d,True)
 if a.task=='baseline' and not dev:raise RuntimeError('REQUIRED_GPU_MISSING')
 if a.task!='baseline' and dev:raise RuntimeError('CPU_WORKER_HAS_VISIBLE_GPU')
 tf.config.experimental.enable_op_determinism();tf.config.experimental.enable_tensor_float_32_execution(False);tf.keras.mixed_precision.set_global_policy('float32');tf.keras.utils.set_random_seed(a.seed)

def make_model():
 base=tf.keras.applications.MobileNet(input_shape=(32,32,3),alpha=.25,weights=None,include_top=False,pooling='avg')
 net=tf.keras.Model(base.input,tf.keras.layers.Dense(10,activation='softmax')(base.output))
 assert net.get_layer('conv1').strides==(2,2) and list(net.get_layer('conv_pw_13_relu').output_shape[1:3])==[1,1]
 return net

def load_data():
 root=ROOT.parent/'inputs';xs=[];ys=[]
 for i in range(1,6):
  guard()
  with (root/f'data_batch_{i}').open('rb') as f:b=pickle.load(f,encoding='bytes')
  xs.append(b[b'data'].reshape(-1,3,32,32).transpose(0,2,3,1));ys.extend(b[b'labels'])
 return np.concatenate(xs),np.asarray(ys,dtype=np.int64)

def prepare():
 inputs=out/'inputs';inputs.mkdir(parents=True,exist_ok=False);images,labels=load_data()
 train=np.load(ROOT.parent/'inputs/train.npy',allow_pickle=False);val=np.load(ROOT.parent/'inputs/validation.npy',allow_pickle=False)
 assert len(train)==45000 and len(val)==5000 and not set(train)&set(val) and len(set(train)|set(val))==50000
 np.save(inputs/'train.npy',train);np.save(inputs/'validation.npy',val)
 for sample in [0,1,2]:
  ids=representative_ids(train,labels,sample,False)[:512];assert len(set(ids))==512 and set(ids)<=set(train);np.save(inputs/f'representative_s{sample}_n512.npy',ids)
 for seed in ([0] if a.mode=='connection' else [0,1,2]):
  guard();tf.keras.backend.clear_session();tf.keras.utils.set_random_seed(seed)
  with tf.device('/CPU:0'):net=make_model()
  np.savez_compressed(inputs/f'A0_s{seed}.npz',**{f'w{i}':w.numpy() for i,w in enumerate(net.weights)})
  atomic_json(inputs/f'A0_s{seed}.json',{'seed':seed,'initialization_device':'CPU','weights_sha256':weights_hash(net),'file_sha256':sha(inputs/f'A0_s{seed}.npz'),'model_config':net.get_config()})
 atomic_json(inputs/'manifest.json',{'status':'COMPLETE','mode':a.mode,'test_used':False,'files':{p.name:sha(p) for p in inputs.glob('*') if p.is_file()}})

class ConnectionLedger(EpochLedger):
 def __init__(self,path,role):
  super().__init__(path,'stage1',role);self.contract.update({'epochs':1,'steps_per_epoch':2,'total_updates':2,'report_epoch':1,'purpose':'short_connection_only_not_formal'})
 def on_train_end(self,logs=None):
  assert len(self.rows)==1 and self.rows[-1]['optimizer_updates']==2
  path=self.path.parent/('last.weights.h5' if self.role=='qat' else 'last.keras')
  if self.role=='qat':self.model.save_weights(path)
  else:self.model.save(path)
  atomic_json(self.path.parent/'fixed_budget_complete.json',{'contract':self.contract,'connection_only':True,'report_model':path.name,'report_model_sha256':sha(path),'history_sha256':sha(self.path)})

class ProgressGuard(tf.keras.callbacks.Callback):
 def __init__(self,path,expected):super().__init__();self.path=path;self.expected=expected
 def on_train_batch_end(self,batch,logs=None):
  if logs and any(not math.isfinite(float(v)) for v in logs.values()):raise RuntimeError('NONFINITE_BATCH_METRIC')
 def on_epoch_end(self,epoch,logs=None):
  guard();data={'task':a.task,'seed':a.seed,'mode':a.mode,'epoch':epoch+1,'expected_epochs':self.expected,'at_unix':time.time(),'metrics':{k:float(v) for k,v in logs.items()}}
  atomic_json(self.path,data);print(json.dumps(data),flush=True)

def train():
 folder=out/f't{a.seed}'/a.task;folder.mkdir(parents=True,exist_ok=False);images,labels=load_data();inputs=out/'inputs'
 ids=np.load(inputs/'train.npy',allow_pickle=False);vid=np.load(inputs/'validation.npy',allow_pickle=False)
 if a.mode=='connection':ids=ids[:256];vid=vid[:32]
 xv=normalize(images[vid]);yv=labels[vid];epochs=1 if a.mode=='connection' else contract('stage1',a.task)['epochs'];steps=2 if a.mode=='connection' else 352
 phase=0 if a.task=='baseline' else 1;start=time.perf_counter();orders,params,evidence=prepare_training(folder,ids,a.seed,epochs,phase)
 atomic_json(folder/'orders_augmentation.json',{'epochs':evidence,'preparation_seconds':time.perf_counter()-start,'train_ids_sha256':sha(inputs/'train.npy')});guard()
 device='/GPU:0' if a.task=='baseline' else '/CPU:0'
 with tf.device(device):
  if a.task=='baseline':
   net=make_model();z=np.load(inputs/f'A0_s{a.seed}.npz',allow_pickle=False);net.set_weights([z[f'w{i}'] for i in range(len(z.files))]);assert weights_hash(net)==json.loads((inputs/f'A0_s{a.seed}.json').read_text())['weights_sha256'];net.compile(optimizer=tf.keras.optimizers.Adam(.001),loss='sparse_categorical_crossentropy',metrics=['accuracy'])
  else:
   base=tf.keras.models.load_model(out/f't{a.seed}/baseline/last.keras',compile=False);net=candidate(base,'C' if a.task=='ordinary' else 'E',learning_rate=1e-5);assert_original_variables(base,net)
   atomic_json(folder/'origin.json',{'A_last_sha256':sha(out/f't{a.seed}/baseline/last.keras'),'initial_original_variable_count':len(base.weights),'optimizer_initial_updates':int(net.optimizer.iterations.numpy())})
  expected_device='GPU:0' if a.task=='baseline' else 'CPU:0';kernels=[w.device for w in net.weights if 'kernel' in w.name];assert kernels and all(expected_device in d for d in kernels)
  ledger=ConnectionLedger(folder,a.task) if a.mode=='connection' else EpochLedger(folder,'stage1',a.task)
  schedule=[learning_rate(a.task,e) for e in range(epochs)]
  cbs=[tf.keras.callbacks.LearningRateScheduler(lambda epoch,lr:schedule[epoch]),ledger,ProgressGuard(folder/'progress.json',epochs)]
  net.fit(dataset(images,labels,orders,params,True),epochs=epochs,steps_per_epoch=steps,validation_data=(xv,yv),validation_batch_size=128,verbose=0,callbacks=cbs)
  assert int(net.optimizer.iterations.numpy())==epochs*steps;guard()
  scores=net.predict(xv,batch_size=128,verbose=0);assert np.isfinite(scores).all();pred=scores.argmax(axis=1);acc=float(np.mean(pred==yv));assert abs(acc-ledger.rows[-1]['val_accuracy'])<1e-6
  np.savez_compressed(folder/'native_predictions.npz',image_ids=vid,labels=yv,predictions=pred,scores=scores)
  atomic_json(folder/'report.json',{'status':'COMPLETE','mode':a.mode,'seed':a.seed,'role':a.task,'epochs_completed':epochs,'updates':epochs*steps,'report_epoch':epochs,'report_model':'last.weights.h5' if a.task=='qat' else 'last.keras','device':expected_device,'variable_devices':sorted(set(w.device for w in net.weights)),'model_weights_sha256':weights_hash(net),'history_sha256':sha(folder/'history.csv'),'native_validation_accuracy':acc,'test_used':False,'stage2_executed':False})

def convert(net,path,reps=None):
 guard();start=time.perf_counter();calls={'invocations':0,'samples':0};c=tf.lite.TFLiteConverter.from_keras_model(net)
 if reps is not None:
  def representative():
   calls['invocations']+=1
   for im in reps:guard();calls['samples']+=1;yield [im[None]]
  c.optimizations=[tf.lite.Optimize.DEFAULT];c.representative_dataset=representative;c.target_spec.supported_ops=[tf.lite.OpsSet.TFLITE_BUILTINS_INT8];c.inference_input_type=tf.int8;c.inference_output_type=tf.int8
 path.write_bytes(c.convert());elapsed=time.perf_counter()-start
 if reps is not None:inspect_integer(path)
 return {'conversion_seconds':elapsed,'representative_callback':calls,'file_bytes':path.stat().st_size,'sha256':sha(path)}

def evaluate(path,x,y,ids):
 it=tf.lite.Interpreter(model_path=str(path),num_threads=8);pred=[];last=None
 for start in range(0,len(y),128):
  guard();batch=x[start:start+128]
  if len(batch)!=last:
   it.resize_tensor_input(it.get_input_details()[0]['index'],batch.shape,strict=True);it.allocate_tensors();inp=it.get_input_details()[0];output=it.get_output_details()[0];last=len(batch)
  if inp['dtype']==np.int8:
   scale,zero=inp['quantization'];assert scale>0;batch=np.clip(np.rint(batch/scale+zero),-128,127).astype(np.int8)
  it.set_tensor(inp['index'],batch);it.invoke();score=it.get_tensor(output['index']);assert np.isfinite(score).all();pred.extend(score.argmax(axis=1))
 pred=np.asarray(pred,dtype=np.int64);np.savez_compressed(path.with_suffix('.predictions.npz'),image_ids=ids,labels=y,predictions=pred,correct=(pred==y))
 return {'samples':len(y),'correct':int(np.sum(pred==y)),'accuracy':float(np.mean(pred==y))}

def deploy():
 dest=out/f't{a.seed}/deployment';dest.mkdir(parents=True,exist_ok=False);images,labels=load_data();inputs=out/'inputs';vid=np.load(inputs/'validation.npy',allow_pickle=False)
 if a.mode=='connection':vid=vid[:32]
 xv=normalize(images[vid]);yv=labels[vid]
 base=tf.keras.models.load_model(out/f't{a.seed}/baseline/last.keras',compile=False);ordinary=tf.keras.models.load_model(out/f't{a.seed}/ordinary/last.keras',compile=False)
 qat=candidate(base,'E',learning_rate=1e-5);qat.load_weights(out/f't{a.seed}/qat/last.weights.h5');assert weights_hash(qat)==json.loads((out/f't{a.seed}/qat/report.json').read_text())['model_weights_sha256']
 shadow=tf.keras.models.clone_model(base);vals=[]
 for w in base.weights:
  match=[v for v in qat.weights if v.name==w.name and v.shape==w.shape];assert len(match)==1,w.name;vals.append(match[0].numpy())
 shadow.set_weights(vals);rows=[]
 for name,net in [('A',base),('C',ordinary),('E_shadow',shadow)]:
  path=dest/f'{name}_fp32.tflite';meta=convert(net,path);ev=evaluate(path,xv,yv,vid);rows.append({'role':name,'training_seed':a.seed,'sampling_seed':None,'format':'FP32','file':str(path.relative_to(ROOT)),**meta,**ev})
 for sampling in ([0] if a.mode=='connection' else [0,1,2]):
  rid=np.load(inputs/f'representative_s{sampling}_n512.npy',allow_pickle=False);assert len(rid)==512;reps=normalize(images[rid])
  for name,net in [('B',base),('D',ordinary),('E',qat)]:
   path=dest/f'{name}_s{sampling}_n512.tflite';meta=convert(net,path,reps);ev=evaluate(path,xv,yv,vid);rows.append({'role':name,'training_seed':a.seed,'sampling_seed':sampling,'format':'INT8','N':512,'representative_ids_sha256':sha(inputs/f'representative_s{sampling}_n512.npy'),'file':str(path.relative_to(ROOT)),**meta,**ev})
  atomic_json(dest/'progress.json',{'task':'deploy','seed':a.seed,'sampling_done':sampling,'rows_completed':len(rows),'at_unix':time.time()});print('DEPLOYED',a.seed,sampling,flush=True)
 atomic_json(dest/'report.json',{'status':'COMPLETE','mode':a.mode,'device':'CPU','test_used':False,'memory_experiment':False,'rows':rows})

configure()
if a.task=='prepare':prepare()
elif a.task=='deploy':deploy()
else:train()
print('WORKER_COMPLETE',a.mode,a.task,a.seed,flush=True)
