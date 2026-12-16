import csv,json,hashlib,sys,os,time
from pathlib import Path
M=Path(__file__).resolve().parents[2];R=M.parent
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1048576),b''):h.update(b)
 return h.hexdigest()
freeze_path=M/'spec/selected_model_freeze.json';freeze=json.loads(freeze_path.read_text());freeze_hash=sha(freeze_path);expected=json.loads((M/'spec/selected_model_freeze_hash.json').read_text())['sha256'];assert freeze_hash==expected
assert len(freeze['models'])==36
for row in freeze['models']:
 model_path=(M/row['file']).resolve();assert model_path.is_relative_to(M) and model_path.suffix=='.tflite';assert sha(model_path)==row['sha256']
data_path=R/'inputs/test_batch'
dest=M/'test/evaluation';dest.mkdir(exist_ok=False)
with (M/'test/test_execution_once.lock').open('x') as f:f.write(json.dumps({'at':time.time(),'freeze_sha256':freeze_hash}))
os.environ.update(CUDA_VISIBLE_DEVICES='-1',TF_DETERMINISTIC_OPS='1',TF_USE_LEGACY_KERAS='1',TF_ENABLE_ONEDNN_OPTS='0',PYTHONDONTWRITEBYTECODE='1')
for key,name in [('TMPDIR','tmp'),('KERAS_HOME','keras'),('XDG_CACHE_HOME','cache')]:
 d=M/'test/runtime'/name;d.mkdir(parents=True,exist_ok=True);os.environ[key]=str(d)
def audit(event,args):
 if event=='open' and isinstance(args[0],(str,bytes)):
  name=os.fsdecode(args[0]);mode=args[1];flags=args[2] if len(args)>2 else 0
  if ('test_batch' in name or '/official_test/' in name) and Path(name).resolve()!=data_path:raise RuntimeError('UNAPPROVED_TEST_PATH')
  writing=(isinstance(mode,str) and any(k in mode for k in 'wax+')) or (isinstance(flags,int) and flags&(os.O_WRONLY|os.O_RDWR|os.O_CREAT))
  if writing and name not in [os.devnull] and not Path(name).resolve().is_relative_to(M):raise RuntimeError('WRITE_OUTSIDE_MAIN')
sys.addaudithook(audit)
import pickle,numpy as np,tensorflow as tf
tf.config.threading.set_intra_op_parallelism_threads(8);tf.config.threading.set_inter_op_parallelism_threads(2);tf.config.experimental.enable_op_determinism();tf.config.experimental.enable_tensor_float_32_execution(False)
assert tf.__version__=='2.21.0'
with data_path.open('rb') as f:raw=pickle.load(f,encoding='bytes')
x=raw[b'data'].reshape(-1,3,32,32).transpose(0,2,3,1).astype(np.float32)/127.5-1.;y=np.asarray(raw[b'labels']);assert len(y)==10000
cache={};results=[]
for row in freeze['models']:
 digest=row['sha256']
 if digest not in cache:
  it=tf.lite.Interpreter(model_path=str(M/row['file']),num_threads=8);pred=[];previous=None
  for first in range(0,len(y),128):
   batch=x[first:first+128]
   if previous!=len(batch):it.resize_tensor_input(it.get_input_details()[0]['index'],batch.shape,strict=True);it.allocate_tensors();i=it.get_input_details()[0];o=it.get_output_details()[0];previous=len(batch)
   if i['dtype']==np.int8:scale,zero=i['quantization'];batch=np.clip(np.rint(batch/scale+zero),-128,127).astype(np.int8)
   it.set_tensor(i['index'],batch);it.invoke();scores=it.get_tensor(o['index']);assert np.isfinite(scores).all();pred.extend(scores.argmax(axis=1))
  pred=np.asarray(pred);np.savez_compressed(dest/f'{digest}.predictions.npz',ids=np.arange(10000),labels=y,predictions=pred);cache[digest]={'correct':int(np.sum(pred==y)),'samples':10000,'predictions_file':f'test/evaluation/{digest}.predictions.npz'}
 results.append({**row,**cache[digest]})
(dest/'results.json').write_text(json.dumps({'status':'COMPLETE','models':results,'freeze_sha256':freeze_hash,'unique_models_evaluated_once':len(cache),'test_used':True},ensure_ascii=False,indent=2)+'\n');print('ONE_SHOT_TEST_COMPLETE')

T=M/'test';models=results
for row in models:row['accuracy_percent']=row['correct']/100
with (T/'model_accuracy.csv').open('x',newline='') as out:
 w=csv.DictWriter(out,fieldnames=['role','training_seed','sampling_seed','format','additional_epochs','samples','correct','accuracy_percent','file','sha256','predictions_file']);w.writeheader();w.writerows({k:r[k] for k in w.fieldnames} for r in models)
