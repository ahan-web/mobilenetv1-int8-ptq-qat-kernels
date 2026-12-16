import tensorflow as tf
import numpy as np
keras=tf.keras
def make():
 keras.backend.clear_session();keras.utils.set_random_seed(a.seed)
 base=keras.applications.MobileNet(input_shape=(32,32,3),alpha=cfg['alpha'],weights=None,include_top=False,pooling='avg');net=keras.Model(base.input,keras.layers.Dense(10,activation='softmax',name='predictions')(base.output))
 def clone(layer):
  c=layer.get_config()
  if layer.name=='conv1':c['strides']=(1,1)
  if layer.name=='conv_dw_2':c.update(strides=(1,1),padding='same')
  if layer.name=='conv_pad_2':c['padding']=((0,0),(0,0))
  if cfg['kernel_gradient_decay']:
   reg=keras.regularizers.serialize(keras.regularizers.L2(cfg['kernel_gradient_decay']/2))
   if isinstance(layer,keras.layers.DepthwiseConv2D):c['depthwise_regularizer']=reg
   elif isinstance(layer,(keras.layers.Conv2D,keras.layers.Dense)):c['kernel_regularizer']=reg
  return layer.__class__.from_config(c)
 adapted=keras.models.clone_model(net,clone_function=clone);adapted.set_weights(net.get_weights());assert list(adapted.get_layer('conv_pw_13_relu').output.shape[1:3])==[4,4];return adapted

def architecture(net):
 layers=[];mac=0
 for l in net.layers:
  value=0
  if isinstance(l,keras.layers.DepthwiseConv2D):value=int(np.prod(l.output.shape[1:]))*int(np.prod(l.kernel_size))
  elif isinstance(l,keras.layers.Conv2D):value=int(np.prod(l.output.shape[1:]))*int(np.prod(l.kernel_size))*int(l.input.shape[-1])//l.groups
  elif isinstance(l,keras.layers.Dense):value=int(l.input.shape[-1])*l.units
  mac+=value;layers.append({'name':l.name,'shape':str(l.output.shape),'parameters':l.count_params(),'MAC':value})
 return {'parameters':net.count_params(),'MAC':mac,'layers':layers,'MAC_scope':'Conv/DWConv/Dense multiplyaccumulate1; no BN pooling activation','alpha':cfg['alpha'],'final_spatial':[4,4]}
