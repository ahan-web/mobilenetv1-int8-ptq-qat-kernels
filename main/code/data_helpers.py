import numpy as np
import tensorflow as tf
import pickle,hashlib
from pathlib import Path
from data_pipeline import normalize
P=Path(__file__).resolve().parents[1];R=P.parent
def load_data():
 xs=[];ys=[]
 for i in range(1,6):
  with (R/'inputs'/f'data_batch_{i}').open('rb') as f:d=pickle.load(f,encoding='bytes')
  xs.append(d[b'data'].reshape(-1,3,32,32).transpose(0,2,3,1));ys.extend(d[b'labels'])
 x=np.concatenate(xs);y=np.asarray(ys,dtype=np.int64);tr=np.load(R/'inputs/train.npy');va=np.load(R/'inputs/validation.npy');assert len(set(tr))==45000 and len(set(va))==5000 and not set(tr)&set(va)
 return x,y,tr,va

def weight_hash(net):return hashlib.sha256(b''.join(w.numpy().tobytes() for w in net.weights)).hexdigest()

def dataset(x,y,orders,params,centers,cutout):
 def batches():
  for order,aug,cc in zip(orders,params,centers):
   for start in range(0,len(order),128):
    ids=order[start:start+128];padded=np.pad(x[ids],((0,0),(4,4),(4,4),(0,0)),constant_values=0);crops=[]
    for j,(top,left,flip) in enumerate(aug[start:start+128]):
     im=padded[j,int(top):int(top)+32,int(left):int(left)+32];crops.append(im[:,::-1] if flip else im)
    batch=normalize(np.asarray(crops,dtype=np.uint8))
    if cutout:
     for j,(cy,cx) in enumerate(cc[start:start+128]):batch[j,max(0,int(cy)-8):min(32,int(cy)+8),max(0,int(cx)-8):min(32,int(cx)+8),:]=0.
    yield batch,y[ids]
 ds=tf.data.Dataset.from_generator(batches,output_signature=(tf.TensorSpec((None,32,32,3),tf.float32),tf.TensorSpec((None,),tf.int64)))
 opts=tf.data.Options();opts.experimental_deterministic=True;opts.threading.private_threadpool_size=1;return ds.with_options(opts).prefetch(1)

def evaluate(path,x,y,ids):
 it=tf.lite.Interpreter(model_path=str(path),num_threads=8);pred=[];previous=None
 for start in range(0,len(y),128):
  guard();batch=x[start:start+128]
  if previous!=len(batch):it.resize_tensor_input(it.get_input_details()[0]['index'],batch.shape,strict=True);it.allocate_tensors();i=it.get_input_details()[0];o=it.get_output_details()[0];previous=len(batch)
  if i['dtype']==np.int8:
   scale,zero=i['quantization'];batch=np.clip(np.rint(batch/scale+zero),-128,127).astype(np.int8)
  it.set_tensor(i['index'],batch);it.invoke();scores=it.get_tensor(o['index']);assert np.isfinite(scores).all();pred.extend(scores.argmax(axis=1))
 pred=np.asarray(pred);np.savez_compressed(path.with_suffix('.predictions.npz'),ids=ids,labels=y,predictions=pred)
 return {'correct':int(np.sum(pred==y)),'samples':len(y),'accuracy_percent':float(np.mean(pred==y)*100)}
