import argparse,time,json,csv,math,hashlib
from runtime import M as P, R, setup, configure, guard
ap=argparse.ArgumentParser();ap.add_argument('task',choices=['prepare','train']);ap.add_argument('--recipe',default='B100_cutout');ap.add_argument('--seed',type=int,choices=[0,1],default=0);a=ap.parse_args()
spec=json.loads((P/'spec/frozen.json').read_text());cfg=spec['baseline_recipe'];assert a.recipe==cfg['id']
setup(a.task=='train')
import numpy as np
import tensorflow as tf
import tensorflow_model_optimization as tfmot
from core import atomic_json,sha
from data_pipeline import normalize,prepare_training
keras=tf.keras
assert tf.__version__=='2.21.0' and tfmot.__version__=='0.8.1'
configure(tf)
keras.utils.set_random_seed(a.seed)
from data_helpers import load_data, weight_hash, dataset
import model_helpers as models
models.a=a
models.cfg=cfg
def prepare():
 out=P/'inputs'/f's{a.seed}';out.mkdir(exist_ok=False);_,_,tr,va=load_data();start=time.perf_counter();n=cfg['epochs']
 orders,aug,evidence=prepare_training(out,tr,a.seed,n,0);np.save(out/'orders.npy',np.asarray(orders));np.save(out/'augmentation.npy',np.asarray(aug));cut=[]
 for epoch,order in enumerate(orders):
  guard();centers=np.asarray([np.random.default_rng(np.random.SeedSequence([20261103,a.seed,epoch,int(i)])).integers(0,32,size=2) for i in order],dtype=np.uint8);cut.append(centers)
  evidence[epoch]['cutout_center_sha256']=hashlib.sha256(centers.tobytes()).hexdigest()
 np.save(out/'cutout_centers.npy',np.asarray(cut));atomic_json(out/'manifest.json',{'seed':a.seed,'epochs':n,'preparation_seconds':time.perf_counter()-start,'evidence':evidence,'files':{p.name:sha(p) for p in out.glob('*.npy')},'test_used':False})

def lr(epoch):
 return .001 if epoch<50 else .0001 if epoch<75 else .00001

class Ledger(keras.callbacks.Callback):
 def __init__(self,out,n,validation_count):super().__init__();self.out=out;self.n=n;self.nval=validation_count;self.rows=[];self.best=-1;self.best_epoch=None
 def on_epoch_begin(self,epoch,logs=None):self.start=time.perf_counter();self.vseconds=0.;self.used=float(keras.backend.get_value(self.model.optimizer.learning_rate))
 def on_test_begin(self,logs=None):self.vstart=time.perf_counter()
 def on_test_end(self,logs=None):self.vseconds+=time.perf_counter()-self.vstart
 def on_train_batch_end(self,batch,logs=None):
  guard()
  if any(not math.isfinite(float(v)) for v in (logs or {}).values()):raise RuntimeError('NONFINITE_BATCH')
 def on_epoch_end(self,epoch,logs=None):
  guard();assert all(math.isfinite(float(v)) for v in logs.values());correct=int(round(float(logs['val_accuracy'])*self.nval));checkpoint_start=time.perf_counter()
  if correct>self.best:
   self.best=correct;self.best_epoch=epoch+1
   self.model.save_weights(self.out/'best.weights.h5')
  self.model.save(self.out/'latest.keras')
  row={'epoch':epoch+1,'learning_rate':self.used,'epoch_seconds':time.perf_counter()-self.start,'validation_seconds':self.vseconds,'checkpoint_seconds':time.perf_counter()-checkpoint_start,'updates':int(self.model.optimizer.iterations.numpy()),'validation_correct':correct,**{k:float(logs[k]) for k in ['loss','accuracy','val_loss','val_accuracy']}}
  self.rows.append(row)
  with (self.out/'history.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(row));w.writeheader();w.writerows(self.rows)
  atomic_json(self.out/'progress.json',{'recipe':a.recipe,'seed':a.seed,'task':a.task,'role':'ordinary','expected_epochs':self.n,'best_correct':self.best,'best_epoch':self.best_epoch,'at_unix':time.time(),**row});print(json.dumps(row),flush=True)
def train():
 out=P/'runs'/f'{a.recipe}_s{a.seed}'
 out.mkdir(parents=True,exist_ok=False);x,y,tr,va=load_data();n=cfg['epochs'];folder=P/'inputs'/f's{a.seed}';orders=np.load(folder/'orders.npy',mmap_mode='r')[:n];aug=np.load(folder/'augmentation.npy',mmap_mode='r')[:n];centers=np.load(folder/'cutout_centers.npy',mmap_mode='r')[:n]
 steps=math.ceil(orders.shape[1]/128);cut=bool(cfg['cutout_length'])
 with tf.device('/CPU:0'):initial=models.make()
 with tf.device('/GPU:0'):
  net=keras.models.clone_model(initial);net.set_weights(initial.get_weights())
  del initial
  origin=weight_hash(net);kernel_devices=[w.device for w in net.weights if 'kernel' in w.name];assert kernel_devices and all('GPU:0' in d for d in kernel_devices)
  opt=keras.optimizers.Adam(lr(0))
  net.compile(optimizer=opt,loss='sparse_categorical_crossentropy',metrics=['accuracy'],jit_compile=True)
  atomic_json(out/'origin.json',{'initial_hash':origin,'config':cfg,'test_used':False,'GPU_kernel_devices':sorted(set(kernel_devices)),'training_samples_per_epoch':orders.shape[1],'validation_samples':len(va),'jit_compile':True,'input_manifest_sha256':sha(folder/'manifest.json'),'cutout_host_preprocessing':cut})
  atomic_json(out/'architecture.json',models.architecture(net))
  ledger=Ledger(out,n,len(va));start=time.perf_counter();net.fit(dataset(x,y,orders,aug,centers,cut),epochs=n,steps_per_epoch=steps,validation_data=(normalize(x[va]),y[va]),validation_batch_size=128,verbose=0,callbacks=[keras.callbacks.LearningRateScheduler(lambda epoch,old:lr(epoch)),ledger]);elapsed=time.perf_counter()-start
  assert len(ledger.rows)==n and int(net.optimizer.iterations.numpy())==steps*n
  net.save(out/'last.keras');net.load_weights(out/'best.weights.h5');best=keras.models.clone_model(net);best.set_weights(net.get_weights());best.save(out/'best.keras')
  atomic_json(out/'complete.json',{'status':'COMPLETE','recipe':a.recipe,'seed':a.seed,'task':a.task,'role':'ordinary','epochs':n,'fit_seconds':elapsed,'final_validation_accuracy':ledger.rows[-1]['val_accuracy'],'best_validation_correct':ledger.best,'best_epoch':ledger.best_epoch,'validation_samples':len(va),'initial_weights_sha256':origin,'reported_weights_sha256':weight_hash(net),'test_used':False,'target_reached':bool(ledger.best>=4500),'report_model':'best.keras','history_sha256':sha(out/'history.csv')})

guard()
if a.task=='prepare':prepare()
else:train()
