import numpy as np
import tensorflow as tf
from tensorflow.lite.python import schema_py_generated as sc
from runtime import guard

def graph_outputs(path):
 m=sc.Model.GetRootAsModel(path.read_bytes(),0);assert m.SubgraphsLength()==1;g=m.Subgraphs(0);names={v:k for k,v in vars(sc.BuiltinOperator).items() if isinstance(v,int)};counts={};out=[]
 def tensor(i):
  t=g.Tensors(i);q=t.Quantization();return {'index':i,'name':t.Name().decode(),'shape':[int(x) for x in t.ShapeAsNumpy()],'scales':[float(q.Scale(j)) for j in range(q.ScaleLength())] if q else [],'zeros':[int(q.ZeroPoint(j)) for j in range(q.ZeroPointLength())] if q else []}
 out.append({'key':'INPUT','op':'INPUT','tensor':tensor(int(g.Inputs(0))),'semantics':{}})
 for oi in range(g.OperatorsLength()):
  op=g.Operators(oi);code=m.OperatorCodes(op.OpcodeIndex());kind=names[max(code.BuiltinCode(),code.DeprecatedBuiltinCode())];counts[kind]=counts.get(kind,0)+1;sem={}
  if kind in ['CONV_2D','DEPTHWISE_CONV_2D','FULLY_CONNECTED']:
   cls={'CONV_2D':sc.Conv2DOptions,'DEPTHWISE_CONV_2D':sc.DepthwiseConv2DOptions,'FULLY_CONNECTED':sc.FullyConnectedOptions}[kind];opts=cls();tab=op.BuiltinOptions();opts.Init(tab.Bytes,tab.Pos);sem['fused_activation']=int(opts.FusedActivationFunction());sem['weight_shape']=tensor(int(op.Inputs(1)))['shape']
  elif kind=='MEAN':
   opts=sc.ReducerOptions();tab=op.BuiltinOptions();opts.Init(tab.Bytes,tab.Pos);sem['keep_dims']=opts.KeepDims();t=g.Tensors(int(op.Inputs(1)));sem['axes']=np.frombuffer(bytes(m.Buffers(t.Buffer()).DataAsNumpy()),np.int32).tolist()
  elif kind=='SOFTMAX':
   opts=sc.SoftmaxOptions();tab=op.BuiltinOptions();opts.Init(tab.Bytes,tab.Pos);sem['beta']=opts.Beta()
  elif kind=='PAD':
   t=g.Tensors(int(op.Inputs(1)));sem['paddings']=np.frombuffer(bytes(m.Buffers(t.Buffer()).DataAsNumpy()),np.int32).tolist()
  else:sem['unsupported_semantic_pairing']=True
  for j in range(op.OutputsLength()):out.append({'key':f'{kind}/{counts[kind]}/{j}','op':kind,'tensor':tensor(int(op.Outputs(j))),'semantics':sem})
 return out

def pair_diagnostics(fp_path,q_path,x):
 ref=graph_outputs(fp_path);quant=graph_outputs(q_path);rm={r['key']:r for r in ref};qm={r['key']:r for r in quant};pairs=[];missing=[]
 for key in sorted(set(rm)|set(qm)):
  if key not in rm or key not in qm:missing.append({'key':key,'reason':'operator/output missing'});continue
  a,b=rm[key],qm[key]
  if a['semantics']!=b['semantics'] or 'unsupported_semantic_pairing' in a['semantics'] or a['tensor']['shape']!=b['tensor']['shape'] or len(b['tensor']['scales'])!=1:
   missing.append({'key':key,'reason':'semantic options, shape or quantization mismatch','FP32':a,'INT8':b});continue
  pairs.append((a,b))
 opts={'num_threads':8,'experimental_preserve_all_tensors':True,'experimental_op_resolver_type':tf.lite.experimental.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES}
 f=tf.lite.Interpreter(model_path=str(fp_path),**opts);q=tf.lite.Interpreter(model_path=str(q_path),**opts);f.allocate_tensors();q.allocate_tensors();fi=f.get_input_details()[0];qi=q.get_input_details()[0];assert fi['dtype']==np.float32 and qi['dtype']==np.int8
 stats={a['key']:{'n':0,'sse':0.,'signal':0.,'ref_min':float('inf'),'ref_max':float('-inf'),'q_min':float('inf'),'q_max':float('-inf'),'max_abs_error':0.,'at_endpoints':0,'ref_outside':0} for a,b in pairs}
 for im in x:
  guard();batch=im[None];f.set_tensor(fi['index'],batch);f.invoke();scale,zero=qi['quantization'];q.set_tensor(qi['index'],np.clip(np.rint(batch/scale+zero),-128,127).astype(np.int8));q.invoke()
  for a,b in pairs:
   av=f.get_tensor(a['tensor']['index']).astype(np.float64);bv=q.get_tensor(b['tensor']['index']);assert bv.dtype==np.int8 and av.shape==bv.shape and np.isfinite(av).all();s=b['tensor']['scales'][0];z=b['tensor']['zeros'][0];deq=(bv.astype(np.float64)-z)*s;err=av-deq;st=stats[a['key']];st['n']+=av.size;st['sse']+=float(np.square(err).sum());st['signal']+=float(np.square(av).sum());st['ref_min']=min(st['ref_min'],float(av.min()));st['ref_max']=max(st['ref_max'],float(av.max()));st['q_min']=min(st['q_min'],float(deq.min()));st['q_max']=max(st['q_max'],float(deq.max()));st['max_abs_error']=max(st['max_abs_error'],float(np.abs(err).max()));st['at_endpoints']+=int(np.sum((bv==-128)|(bv==127)));st['ref_outside']+=int(np.sum((av<(-128-z)*s)|(av>(127-z)*s)))
 rows=[]
 for a,b in pairs:
  st=stats[a['key']];s=b['tensor']['scales'][0];z=b['tensor']['zeros'][0];state='FINITE' if st['signal']>0 and st['sse']>0 else 'ZERO_ERROR' if st['sse']==0 else 'ZERO_SIGNAL'
  rows.append({'layer_key':a['key'],'FP32_tensor':a['tensor']['name'],'INT8_tensor':b['tensor']['name'],'shape':str(a['tensor']['shape']),'images':len(x),'elements':st['n'],'FP32_min':st['ref_min'],'FP32_max':st['ref_max'],'INT8_dequant_min':st['q_min'],'INT8_dequant_max':st['q_max'],'representable_min':(-128-z)*s,'representable_max':(127-z)*s,'scale':s,'zero_point':z,'MSE':st['sse']/st['n'],'max_abs_error':st['max_abs_error'],'SQNR_dB':float(10*np.log10(st['signal']/st['sse'])) if state=='FINITE' else None,'SQNR_state':state,'endpoint_fraction':st['at_endpoints']/st['n'],'reference_outside_representable_fraction':st['ref_outside']/st['n']})
 return rows,missing
