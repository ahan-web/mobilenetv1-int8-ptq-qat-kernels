import hashlib
import numpy as np
import tensorflow as tf

def normalize(x):return x.astype(np.float32)/127.5-1.0

def augmentation_parameters(seed,epoch,original,phase):
    rng=np.random.Generator(np.random.PCG64(np.random.SeedSequence([20261013,phase,seed,epoch,int(original)])))
    return int(rng.integers(0,9)),int(rng.integers(0,9)),bool(rng.random()<.5)

def prepare_training(directory,train_ids,seed,epochs,phase,augment=True,evidence_enabled=True):
    rng=np.random.default_rng(seed)
    orders=[];params=[];evidence=[]
    for epoch in range(epochs):
        order=train_ids[rng.permutation(len(train_ids))]
        aug=np.asarray([augmentation_parameters(seed,epoch,i,phase) for i in order],dtype=np.uint8) if augment else np.zeros((len(order),3),dtype=np.uint8)
        orders.append(order);params.append(aug)
        if evidence_enabled:evidence.append({'epoch_zero_based':epoch,'order_array_sha256':hashlib.sha256(order.astype('<i8').tobytes()).hexdigest(),
                         'augmentation_parameter_sha256':hashlib.sha256(aug.tobytes()).hexdigest(),'samples':len(order)})
    # Serialization/hash diagnostics are performed by the caller outside official cost.
    return orders,params,evidence

def dataset(images,labels,orders,params,augment):
    def batches():
        for order,aug in zip(orders,params):
            for start in range(0,len(order),128):
                ids=order[start:start+128];x=images[ids]
                if augment:
                    padded=np.pad(x,((0,0),(4,4),(4,4),(0,0)),mode='constant',constant_values=0)
                    crops=[]
                    for j,(top,left,flip) in enumerate(aug[start:start+128]):
                        im=padded[j,int(top):int(top)+32,int(left):int(left)+32,:]
                        crops.append(im[:,::-1,:] if flip else im)
                    x=np.asarray(crops,dtype=np.uint8)
                yield normalize(x),labels[ids]
    ds=tf.data.Dataset.from_generator(batches,output_signature=(tf.TensorSpec((None,32,32,3),tf.float32),tf.TensorSpec((None,),tf.int64)))
    options=tf.data.Options();options.experimental_deterministic=True;options.threading.private_threadpool_size=1
    return ds.with_options(options)
