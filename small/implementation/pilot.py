"""Seed0 fixed-budget pilot and bounded preflight; never loads the official test set."""
import os,sys,argparse,time,json,csv,pickle,math,hashlib,importlib.metadata
from pathlib import Path
R=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser();p.add_argument('task',choices=['prepare','smoke','train','deploy','timing']);p.add_argument('--variant',choices=['M0_025','M0_050','S1','S2'],default='S1');p.add_argument('--role',choices=['ordinary','qat'],default='ordinary');a=p.parse_args()
os.environ.update(CUDA_VISIBLE_DEVICES='0' if a.task=='train' else '-1',TF_DETERMINISTIC_OPS='1',TF_CPP_MIN_LOG_LEVEL='2',PYTHONDONTWRITEBYTECODE='1',MPLBACKEND='Agg')
for k,n in [('TMPDIR','tmp'),('CUDA_CACHE_PATH','cuda'),('XDG_CACHE_HOME','cache'),('MPLCONFIGDIR','mpl'),('KERAS_HOME','keras')]:
 d=R/'runtime'/n;d.mkdir(parents=True,exist_ok=True);os.environ[k]=str(d)
def audit(event,args):
 if event=='open' and isinstance(args[0],(str,bytes)):
  path=os.fsdecode(args[0])
  if 'test_batch' in path or '/official_test/' in path:raise RuntimeError('OFFICIAL_TEST_ACCESS_FORBIDDEN')
  mode=args[1];flags=args[2] if len(args)>2 else 0
  writing=(isinstance(mode,str) and any(x in mode for x in 'wax+')) or (isinstance(flags,int) and flags & (os.O_WRONLY|os.O_RDWR|os.O_CREAT))
  if writing and path not in [os.devnull] and not Path(path).resolve().is_relative_to(R):raise RuntimeError('WRITE_OUTSIDE_NEW_ROOT '+path)
sys.addaudithook(audit)
import numpy as np
import tensorflow as tf
from core import atomic_json,sha
from model_data import normalize,prepare_training,dataset
sys.path.append(str(R.parent/'main/code'))
from memory_estimate import static_footprint
from integer import inspect_integer
specpath=Path(__file__);frozen=sha(specpath)
def guard():
 if sha(specpath)!=frozen:raise RuntimeError('FROZEN_PROTOCOL_CHANGED')
started=time.monotonic();guard()
for name,version in [('tensorflow','2.14.1'),('keras','2.14.0'),('tensorflow-model-optimization','0.7.5'),('numpy','1.26.4')]:assert importlib.metadata.version(name)==version
for d in tf.config.list_physical_devices('GPU'):tf.config.experimental.set_memory_growth(d,True)
if a.task=='train':assert tf.config.list_physical_devices('GPU'),'GPU required'
tf.config.threading.set_intra_op_parallelism_threads(8);tf.config.threading.set_inter_op_parallelism_threads(2)
tf.config.experimental.enable_op_determinism();tf.config.experimental.enable_tensor_float_32_execution(False);tf.keras.mixed_precision.set_global_policy('float32');tf.keras.utils.set_random_seed(0)
def make():
 tf.keras.backend.clear_session();tf.keras.utils.set_random_seed(0)
 alpha=.25 if a.variant=='M0_025' else .5
 base=tf.keras.applications.MobileNet(input_shape=(32,32,3),alpha=alpha,weights=None,include_top=False,pooling='avg');net=tf.keras.Model(base.input,tf.keras.layers.Dense(10,activation='softmax',name='predictions')(base.output))
 if a.variant in ['S1','S2']:
  def clone(layer):
   c=layer.get_config()
   if layer.name=='conv1':c['strides']=(1,1)
   if a.variant=='S2' and layer.name=='conv_dw_2':c['strides']=(1,1);c['padding']='same'
   if a.variant=='S2' and layer.name=='conv_pad_2':c['padding']=((0,0),(0,0))
   return layer.__class__.from_config(c)
  adapted=tf.keras.models.clone_model(net,clone_function=clone);adapted.set_weights(net.get_weights());net=adapted
 expected=2 if a.variant=='S1' else 4 if a.variant=='S2' else 1
 assert tuple(net.get_layer('conv_pw_13_relu').output_shape[1:3])==(expected,expected)
 return net

def data():
 xs=[];ys=[]
 for i in range(1,6):
  with (R.parent/'inputs'/f'data_batch_{i}').open('rb') as f:b=pickle.load(f,encoding='bytes')
  xs.append(b[b'data'].reshape(-1,3,32,32).transpose(0,2,3,1));ys.extend(b[b'labels'])
 x=np.concatenate(xs);y=np.asarray(ys,dtype=np.int64);tr=np.load(R.parent/'inputs/train.npy');va=np.load(R.parent/'inputs/validation.npy');assert len(tr)==45000 and len(va)==5000 and not set(tr)&set(va)
 return x,y,tr,va

def convert(net,path,reps=None):
 start=time.perf_counter();c=tf.lite.TFLiteConverter.from_keras_model(net);used=[]
 if reps is not None:
  def representative():
   for x in reps:used.append(1);yield [x[None]]
  c.optimizations=[tf.lite.Optimize.DEFAULT];c.representative_dataset=representative;c.target_spec.supported_ops=[tf.lite.OpsSet.TFLITE_BUILTINS_INT8];c.inference_input_type=tf.int8;c.inference_output_type=tf.int8
 path.write_bytes(c.convert())
 if reps is not None:inspect_integer(path);assert len(used)==512
 memory=static_footprint(path);atomic_json(path.with_suffix('.memory.json'),memory)
 return {'file':str(path.relative_to(R)),'sha256':sha(path),'file_bytes':path.stat().st_size,'conversion_seconds':time.perf_counter()-start,'static_peak_bytes':memory['estimated_live_tensor_peak_bytes'],'representative_samples':len(used)}

def prepare():
 start=time.perf_counter();_,labels,tr,va=data();orders,params,evidence=prepare_training(R/'inputs',tr,0,50,0)
 np.save(R/'inputs/orders.npy',np.asarray(orders));np.save(R/'inputs/augmentation.npy',np.asarray(params));np.save(R/'inputs/representative512.npy',np.random.default_rng(0).permutation(tr)[:512])
 atomic_json(R/'inputs/preparation.json',{'seconds':time.perf_counter()-start,'epochs':evidence,'training_only':True,'files':{p.name:sha(p) for p in (R/'inputs').glob('*.npy')}})

def smoke():
 out=R/'preflight'/a.variant;out.mkdir(exist_ok=False)
 with tf.device('/CPU:0'):net=make()
 shapes=[];mac=0
 for l in net.layers:
  row={'name':l.name,'class':l.__class__.__name__,'output_shape':str(l.output_shape),'parameters':l.count_params(),'MAC':0}
  if isinstance(l,tf.keras.layers.DepthwiseConv2D):row['MAC']=int(np.prod(l.output_shape[1:]))*int(np.prod(l.kernel_size))
  elif isinstance(l,tf.keras.layers.Conv2D):row['MAC']=int(np.prod(l.output_shape[1:]))*int(np.prod(l.kernel_size))*int(l.input_shape[-1])//l.groups
  elif isinstance(l,tf.keras.layers.Dense):row['MAC']=int(l.input_shape[-1])*l.units
  mac+=row['MAC'];shapes.append(row)
 net.save_weights(out/'initial.weights.h5');x,y,tr,va=data();rep=np.load(R/'inputs/representative512.npy');files={}
 for typ,reps in [('FP32',None),('INT8',normalize(x[rep]))]:files[typ]=convert(net,out/(typ+'.tflite'),reps)
 atomic_json(out/'architecture.json',{'variant':a.variant,'alpha':.25 if a.variant=='M0_025' else .5,'parameters':net.count_params(),'trainable_parameters':sum(int(np.prod(w.shape)) for w in net.trainable_weights),'MAC_conv_dense_per_image':mac,'MAC_scope':'one multiply-accumulate counts as one; convolution+depthwise+dense only, BN/activations/pooling excluded','final_feature_shape':net.get_layer('conv_pw_13_relu').output_shape[1:],'layers':shapes,'files':files,'random_weights':True,'accuracy_not_evaluated':True,'initial_weights_sha256':hashlib.sha256(b''.join(w.numpy().tobytes() for w in net.weights)).hexdigest()})
 print('SMOKE_COMPLETE',a.variant,net.count_params(),mac,files,flush=True)

class Ledger(tf.keras.callbacks.Callback):
 def __init__(self,out,total):super().__init__();self.out=out;self.total=total;self.rows=[]
 def on_epoch_begin(self,epoch,logs=None):self.begin=time.perf_counter();self.vtime=0.;self.lr=float(tf.keras.backend.get_value(self.model.optimizer.learning_rate))
 def on_test_begin(self,logs=None):self.vbegin=time.perf_counter()
 def on_test_end(self,logs=None):self.vtime+=time.perf_counter()-self.vbegin
 def on_train_batch_end(self,batch,logs=None):
  guard()
  if any(not math.isfinite(float(v)) for v in (logs or {}).values()):raise RuntimeError('NONFINITE_METRIC')
 def on_epoch_end(self,epoch,logs=None):
  guard();assert all(math.isfinite(float(v)) for v in logs.values())
  row={'epoch':epoch+1,'learning_rate':self.lr,'epoch_seconds':time.perf_counter()-self.begin,'validation_seconds':self.vtime,'updates':int(self.model.optimizer.iterations.numpy()),**{k:float(logs[k]) for k in ['loss','accuracy','val_loss','val_accuracy']}}
  self.rows.append(row)
  with (self.out/'history.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(row));w.writeheader();w.writerows(self.rows)
  atomic_json(self.out/'progress.json',{'variant':a.variant,'task':a.task,'role':a.role,'expected_epochs':self.total,'at_unix':time.time(),**row});print(json.dumps(row),flush=True)
  if a.task=='train':
   self.model.save_weights(self.out/'latest.weights.h5')

def training(timing=False):
 out=R/('preflight/timing' if timing else 'pilot')/a.variant
 if timing:out=out/a.role
 out.mkdir(parents=True,exist_ok=False);x,y,tr,va=data();orders=np.load(R/'inputs/orders.npy',mmap_mode='r');params=np.load(R/'inputs/augmentation.npy',mmap_mode='r');n=2 if timing else 50
 with tf.device('/CPU:0' if timing else '/GPU:0'):
  if timing:
   from weights import candidate
   base=tf.keras.models.load_model(R/'pilot'/a.variant/'last.keras',compile=False);net=candidate(base,'C' if a.role=='ordinary' else 'E',learning_rate=1e-5)
  else:
   net=make();net.load_weights(R/'preflight'/a.variant/'initial.weights.h5');net.compile(optimizer=tf.keras.optimizers.Adam(.001),loss='sparse_categorical_crossentropy',metrics=['accuracy'])
  dev='CPU:0' if timing else 'GPU:0';assert all(dev in w.device for w in net.weights if 'kernel' in w.name)
  ledger=Ledger(out,n)
  schedule=lambda e,lr:1e-5 if timing or e+1>=38 else 1e-4 if e+1>=25 else 1e-3
  t=time.perf_counter();net.fit(dataset(x,y,orders[:n],params[:n],True),epochs=n,steps_per_epoch=352,validation_data=(normalize(x[va]),y[va]),validation_batch_size=128,verbose=0,callbacks=[tf.keras.callbacks.LearningRateScheduler(schedule),ledger]);elapsed=time.perf_counter()-t
  assert len(ledger.rows)==n and int(net.optimizer.iterations)==352*n
  if not timing:net.save(out/'last.keras')
  atomic_json(out/'complete.json',{'status':'COMPLETE','variant':a.variant,'role':a.role if timing else 'baseline','epochs_completed':n,'report_epoch':n,'fit_seconds':elapsed,'last_validation_accuracy':ledger.rows[-1]['val_accuracy'],'best_validation_diagnostic_only':max(r['val_accuracy'] for r in ledger.rows),'device':dev,'test_used':False,'formal_experiment':False,'history_sha256':sha(out/'history.csv'),'saved_model_sha256':None if timing else sha(out/'last.keras')})

def evaluate(path,x,y):
 it=tf.lite.Interpreter(model_path=str(path),num_threads=8);pred=[];previous=None
 for start in range(0,len(y),128):
  batch=x[start:start+128]
  if previous!=len(batch):
   it.resize_tensor_input(it.get_input_details()[0]['index'],batch.shape,strict=True);it.allocate_tensors();i=it.get_input_details()[0];o=it.get_output_details()[0];previous=len(batch)
  if i['dtype']==np.int8:
   scale,zero=i['quantization'];batch=np.clip(np.rint(batch/scale+zero),-128,127).astype(np.int8)
  it.set_tensor(i['index'],batch);it.invoke();scores=it.get_tensor(o['index']);assert np.isfinite(scores).all();pred.extend(scores.argmax(axis=1))
 pred=np.asarray(pred);np.save(path.with_suffix('.validation_predictions.npy'),pred)
 return {'correct':int(np.sum(pred==y)),'samples':len(y),'accuracy_percent':float(np.mean(pred==y)*100)}

def deploy():
 out=R/'pilot'/a.variant/'deployment';out.mkdir(exist_ok=False);x,y,tr,va=data();net=tf.keras.models.load_model(R/'pilot'/a.variant/'last.keras',compile=False);reps=normalize(x[np.load(R/'inputs/representative512.npy')]);files={}
 for typ,representative in [('FP32',None),('INT8',reps)]:
  path=out/(typ+'.tflite');files[typ]={**convert(net,path,representative),**evaluate(path,normalize(x[va]),y[va])}
 atomic_json(out/'report.json',{'files':files,'PTQ_loss_pp':files['FP32']['accuracy_percent']-files['INT8']['accuracy_percent'],'pilot_reference_only':True,'architecture_selection_uses_native_FP32_only':True,'test_used':False})

{'prepare':prepare,'smoke':smoke,'train':training,'deploy':deploy,'timing':lambda:training(True)}[a.task]()
print('WORKER_COMPLETE',a.task,a.variant,flush=True)
