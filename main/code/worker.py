import argparse,json,time,csv,math,hashlib,traceback
from pathlib import Path
from runtime import M,R,setup,configure,guard
p=argparse.ArgumentParser();p.add_argument('task',choices=['prepare','train','deploy_baseline','deploy_extra']);p.add_argument('--seed',type=int,choices=[0,1,2],default=2);p.add_argument('--role',choices=['baseline','ordinary','qat'],default='baseline');p.add_argument('--epochs',type=int,default=100);p.add_argument('--smoke',action='store_true');a=p.parse_args()
setup(a.task=='train')
import numpy as np
import tensorflow as tf
import tensorflow_model_optimization as tfmot
import importlib.metadata
from core import atomic_json,sha
import data_helpers as data
from data_pipeline import prepare_training
import model_helpers as models
from units import inspect,compare
from memory_estimate import static_footprint
S=json.loads((M/'spec/frozen.json').read_text());keras=tf.keras;configure(tf);keras.utils.set_random_seed(a.seed);data.guard=guard;models.a=a;models.cfg=S['baseline_recipe']
assert tf.__version__=='2.21.0' and tfmot.__version__=='0.8.1' and importlib.metadata.version('tf-keras')=='2.21.0'
def read(p):return json.loads(p.read_text())
def base_path(seed):return R/S['baseline_reuse'][str(seed)]['model'] if str(seed) in S['baseline_reuse'] else M/'runs'/f'A_s{seed}'/'best.keras'
def input_folder(seed):return R/S['baseline_reuse'][str(seed)]['training_input_folder'] if str(seed) in S['baseline_reuse'] else M/'inputs'/f's{seed}'
def run_folder():return (M/'preflight'/f'{a.role}_s{a.seed}' if a.smoke else M/'runs'/f'A_s{a.seed}' if a.role=='baseline' else M/'runs'/f'e{a.epochs}'/f's{a.seed}'/a.role)
def verify_original(base,net):
 rows=[]
 for w in base.weights:
  match=[v for v in net.weights if v.name==w.name and v.shape==w.shape];assert len(match)==1,w.name;assert np.array_equal(w.numpy(),match[0].numpy()),w.name;rows.append(w.name)
 return rows
def make_extra(role):
 keras.backend.clear_session();keras.utils.set_random_seed(a.seed);base=keras.models.load_model(base_path(a.seed),compile=False)
 if role=='qat':net=tfmot.quantization.keras.quantize_model(base)
 else:net=keras.models.clone_model(base);net.set_weights(base.get_weights())
 verify_original(base,net);return base,net
def shadow(base,qat):
 net=keras.models.clone_model(base);vals=[];mapping=[]
 for w in base.weights:
  matches=[v for v in qat.weights if v.name==w.name and v.shape==w.shape];assert len(matches)==1,w.name;vals.append(matches[0].numpy());mapping.append({'name':w.name,'shape':w.shape.as_list()})
 net.set_weights(vals);assert all(np.array_equal(w.numpy(),v) for w,v in zip(net.weights,vals));return net,mapping

def prepare():
 x,y,tr,va=data.load_data();rows=[]
 for sampling in S['sampling_seeds']:
  ids=np.random.default_rng(sampling).permutation(tr)[:512];assert len(set(ids))==512 and set(ids)<=set(tr);path=M/'inputs'/f'representative_s{sampling}.npy';np.save(path,ids);rows.append({'sampling_seed':sampling,'sha256':sha(path),'class_counts':np.bincount(y[ids],minlength=10).tolist()})
 assert np.array_equal(np.load(M/'inputs/representative_s0.npy'),np.load(R/'inputs/representative512.npy'))
 excluded=set().union(*(set(np.load(M/'inputs'/f'representative_s{s}.npy')) for s in S['sampling_seeds']));ids=np.array([i for i in sorted(tr) if i not in excluded][:128]);np.save(M/'inputs/diagnostic128.npy',ids)
 folder=M/'inputs/s2';folder.mkdir(exist_ok=False);t=time.perf_counter();orders,aug,evidence=prepare_training(folder,tr,2,100,0);np.save(folder/'orders.npy',orders);np.save(folder/'augmentation.npy',aug);cut=[]
 for epoch,order in enumerate(orders):
  guard();centers=np.asarray([np.random.default_rng(np.random.SeedSequence([20261103,2,epoch,int(i)])).integers(0,32,size=2) for i in order],dtype=np.uint8);cut.append(centers);evidence[epoch]['cutout_center_sha256']=hashlib.sha256(centers.tobytes()).hexdigest()
 np.save(folder/'cutout_centers.npy',np.asarray(cut));atomic_json(folder/'manifest.json',{'seed':2,'epochs':100,'seconds':time.perf_counter()-t,'evidence':evidence,'files':{f.name:sha(f) for f in folder.glob('*.npy')},'test_used':False})
 atomic_json(M/'inputs/manifest.json',{'representatives':rows,'diagnostic128_sha256':sha(M/'inputs/diagnostic128.npy'),'diagnostic_excludes_all_representatives':True,'train_sha256':sha(R/'inputs/train.npy'),'validation_sha256':sha(R/'inputs/validation.npy'),'test_used':False})

def train():
 baseline=a.role=='baseline';n=2 if a.smoke else a.epochs
 if not a.smoke:assert n==(100 if baseline else a.epochs) and (baseline or n in [5,10,20])
 out=run_folder();out.mkdir(parents=True,exist_ok=False);x,y,tr,va=data.load_data();folder=input_folder(a.seed);orders=np.load(folder/'orders.npy',mmap_mode='r')[:n];aug=np.load(folder/'augmentation.npy',mmap_mode='r')[:n];centers=np.load(folder/'cutout_centers.npy',mmap_mode='r')[:n]
 if a.smoke:orders=orders[:,:512];aug=aug[:,:512];centers=centers[:,:512];va=va[:128]
 steps=math.ceil(orders.shape[1]/128)
 if baseline:
  with tf.device('/CPU:0'):initial=models.make()
 with tf.device('/GPU:0'):
  if baseline:
   net=keras.models.clone_model(initial);net.set_weights(initial.get_weights());base=None
  else:base,net=make_extra(a.role)
  devices=sorted(set(w.device for w in net.weights if 'kernel' in w.name));assert devices and all('GPU:0' in v for v in devices)
  def lr(e):return (.001 if e<50 else .0001 if e<75 else .00001) if baseline else .00001
  net.compile(optimizer=keras.optimizers.Adam(lr(0)),loss='sparse_categorical_crossentropy',metrics=['accuracy'],jit_compile=True)
  origin={'role':a.role,'seed':a.seed,'base_file':str(base_path(a.seed).relative_to(R)) if not baseline else None,'base_sha256':sha(base_path(a.seed)) if not baseline else None,'initial_weights_sha256':data.weight_hash(net),'input_manifest_sha256':sha(folder/'manifest.json'),'data_epoch0_prefix':True,'training_samples':orders.shape[1],'validation_samples':len(va),'epochs':n,'GPU_kernel_devices':devices,'jit_compile':True,'original_variables_checked':len(base.weights) if base else None,'test_used':False,'versions':{name:importlib.metadata.version(name) for name in ['tensorflow','tensorflow-model-optimization','tf-keras','numpy']}}
  atomic_json(out/'origin.json',origin);atomic_json(out/'architecture.json',models.architecture(base if base else net));rows=[];best=-1;best_epoch=None
  class Ledger(keras.callbacks.Callback):
   def on_epoch_begin(self,epoch,logs=None):self.start=time.perf_counter()
   def on_train_batch_end(self,batch,logs=None):
    guard();assert all(math.isfinite(float(v)) for v in logs.values())
   def on_epoch_end(self,epoch,logs=None):
    nonlocal best,best_epoch
    guard();assert all(math.isfinite(float(v)) for v in logs.values());correct=int(round(float(logs['val_accuracy'])*len(va)))
    if correct>best:
     best=correct;best_epoch=epoch+1
     if baseline:net.save_weights(out/'best.weights.h5')
    net.save(out/'latest.keras');row={'epoch':epoch+1,'epoch_seconds':time.perf_counter()-self.start,'learning_rate':float(keras.backend.get_value(net.optimizer.learning_rate)),'updates':int(net.optimizer.iterations.numpy()),'validation_correct':correct,'weights_sha256':data.weight_hash(net),'metrics_hex':json.dumps({k:float(v).hex() for k,v in logs.items()},sort_keys=True),**{k:float(v) for k,v in logs.items()}}
    rows.append(row)
    with (out/'history.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(row));w.writeheader();w.writerows(rows)
    atomic_json(out/'progress.json',{'role':a.role,'seed':a.seed,'total':n,'best_correct':best,'best_epoch':best_epoch,**row});print(json.dumps({'out':str(out.relative_to(M)),**row}),flush=True)
  t=time.perf_counter();net.fit(data.dataset(x,y,orders,aug,centers,True),epochs=n,steps_per_epoch=steps,validation_data=(data.normalize(x[va]),y[va]),validation_batch_size=128,verbose=0,callbacks=[keras.callbacks.LearningRateScheduler(lambda e,old:lr(e)),Ledger()]);elapsed=time.perf_counter()-t
  assert len(rows)==n and int(net.optimizer.iterations.numpy())==n*steps;net.save(out/'last.keras')
  if baseline:
   net.load_weights(out/'best.weights.h5');selected=keras.models.clone_model(net);selected.set_weights(net.get_weights());selected.save(out/'best.keras')
  np.savez_compressed(out/'weights.npz',**{f'w{i}':w.numpy() for i,w in enumerate(net.weights)})
  atomic_json(out/'variables.json',[{'name':w.name,'shape':w.shape.as_list()} for w in net.weights])
  atomic_json(out/'complete.json',{'status':'COMPLETE','role':a.role,'seed':a.seed,'epochs':n,'updates':steps*n,'training_images':orders.shape[1],'validation_images':len(va),'fit_seconds':elapsed,'best_correct':best,'best_epoch':best_epoch,'final_correct':rows[-1]['validation_correct'],'weights_sha256':data.weight_hash(net),'report_model':'best.keras' if baseline else 'last.keras','history_sha256':sha(out/'history.csv'),'test_used':False,'smoke':a.smoke})

def convert_one(net,path,role,sampling=None,epochs=0):
 guard();t=time.perf_counter();c=tf.lite.TFLiteConverter.from_keras_model(net);calls=[]
 if sampling is not None:
  ids=np.load(M/'inputs'/f'representative_s{sampling}.npy');reps=data.normalize(images[ids])
  def representative():
   for im in reps:calls.append(1);yield [im[None]]
  c.optimizations=[tf.lite.Optimize.DEFAULT];c.representative_dataset=representative;c.target_spec.supported_ops=[tf.lite.OpsSet.TFLITE_BUILTINS_INT8];c.inference_input_type=tf.int8;c.inference_output_type=tf.int8
  assert hasattr(c,'_experimental_disable_per_channel_quantization_for_dense_layers');c._experimental_disable_per_channel_quantization_for_dense_layers=role in ['B','D']
 path.write_bytes(c.convert());conversion=time.perf_counter()-t;unit=None
 if sampling is not None:
  unit=inspect(path,path.parent/(path.stem+'_units'));gold=read(M/'spec/units.json');result=compare(unit,gold);atomic_json(path.with_suffix('.unit_check.json'),result);assert result['all_units_match'],result
  assert all(op['bias_scale_product_matches'] for op in unit['weighted_ops'])
 footprint=static_footprint(path);atomic_json(path.with_suffix('.memory.json'),footprint);t=time.perf_counter();ev=data.evaluate(path,data.normalize(images[val]),labels[val],val)
 return {'role':role,'training_seed':a.seed,'sampling_seed':sampling,'additional_epochs':epochs,'file':str(path.relative_to(M)),'predictions_file':str(path.with_suffix('.predictions.npz').relative_to(M)),'sha256':sha(path),'file_bytes':path.stat().st_size,'format':'FP32' if sampling is None else 'INT8','conversion_seconds':conversion,'evaluation_seconds':time.perf_counter()-t,'representative_samples':len(calls),'static_peak_bytes':footprint['estimated_live_tensor_peak_bytes'],'unit_match':True if unit else None,'test_used':False,**ev}
def deploy_baseline():
 global images,labels,val
 images,labels,tr,val=data.load_data();out=M/'deployments'/f'A_s{a.seed}';out.mkdir(exist_ok=False);net=keras.models.load_model(base_path(a.seed),compile=False)
 rows=[convert_one(net,out/'A_fp32.tflite','A')]
 for s in S['sampling_seeds']:rows.append(convert_one(net,out/f'B_s{s}.tflite','B',s))
 atomic_json(out/'report.json',{'rows':rows,'test_used':False})
def deploy_extra():
 global images,labels,val
 images,labels,tr,val=data.load_data();root=M/'runs'/f'e{a.epochs}'/f's{a.seed}';out=M/'deployments'/f'e{a.epochs}_s{a.seed}';out.mkdir(exist_ok=False);base,qat=make_extra('qat');z=np.load(root/'qat/weights.npz',allow_pickle=False);qat.set_weights([z[f'w{i}'] for i in range(len(z.files))]);assert data.weight_hash(qat)==read(root/'qat/complete.json')['weights_sha256'];ordinary=keras.models.load_model(root/'ordinary/last.keras',compile=False);assert data.weight_hash(ordinary)==read(root/'ordinary/complete.json')['weights_sha256'];float_qat,mapping=shadow(base,qat);float_qat.save(out/'E_shadow.keras');atomic_json(out/'shadow_mapping.json',{'mapped_original_variables':mapping,'weights_from_trained_QAT_exact':True})
 rows=[convert_one(ordinary,out/'C_fp32.tflite','C',epochs=a.epochs),convert_one(float_qat,out/'E_shadow_fp32.tflite','E_shadow',epochs=a.epochs)]
 for s in S['sampling_seeds']:
  for role,net in [('D',ordinary),('E',qat)]:rows.append(convert_one(net,out/f'{role}_s{s}.tflite',role,s,a.epochs))
 atomic_json(out/'report.json',{'rows':rows,'test_used':False})
guard()
try:{'prepare':prepare,'train':train,'deploy_baseline':deploy_baseline,'deploy_extra':deploy_extra}[a.task]()
except BaseException:traceback.print_exc();raise
print('MAIN_WORKER_COMPLETE',a.task,a.seed,a.role,a.epochs,a.smoke,flush=True)
