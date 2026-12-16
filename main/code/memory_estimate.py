import numpy as np

def static_footprint(path):
 """FlatBuffer graph payload/liveness estimate, NOT interpreter RAM or TFLM arena.
 Single static subgraph only; conservative no in-place aliases, includes output production overlap.
 """
 from tensorflow.lite.python import schema_py_generated as schema
 m=schema.Model.GetRootAsModel(path.read_bytes(),0)
 if m.SubgraphsLength()!=1:raise NotImplementedError('Control flow/multi-subgraph needs branch-aware analysis')
 sg=m.Subgraphs(0);widths={schema.TensorType.FLOAT32:4,schema.TensorType.FLOAT16:2,schema.TensorType.INT8:1,schema.TensorType.UINT8:1,schema.TensorType.INT32:4,schema.TensorType.INT64:8,schema.TensorType.BOOL:1}
 rows=[];constant_buffers=set();birth={};last={}
 for i in range(sg.TensorsLength()):
  t=sg.Tensors(i);dims=[int(t.Shape(j)) for j in range(t.ShapeLength())]
  if any(v<0 for v in dims) or t.Type() not in widths:raise NotImplementedError('Dynamic/unsupported tensor')
  n=int(np.prod(dims))*widths[t.Type()];constant=m.Buffers(t.Buffer()).DataLength()>0
  if constant:constant_buffers.add(t.Buffer())
  rows.append({'index':i,'name':t.Name().decode(),'shape':dims,'bytes':n,'constant':constant})
 for i in sg.InputsAsNumpy():birth[int(i)]=-1;last[int(i)]=0
 for k in range(sg.OperatorsLength()):
  op=sg.Operators(k)
  for i in op.InputsAsNumpy():
   if i>=0:last[int(i)]=max(k,last.get(int(i),k))
  for i in op.OutputsAsNumpy():
   if i>=0:birth[int(i)]=k;last.setdefault(int(i),k)
 for i in sg.OutputsAsNumpy():last[int(i)]=sg.OperatorsLength()
 kernel_ids=set();bias_ids=set()
 for k in range(sg.OperatorsLength()):
  op=sg.Operators(k);oc=m.OperatorCodes(op.OpcodeIndex());code=max(oc.BuiltinCode(),oc.DeprecatedBuiltinCode())
  if code in [schema.BuiltinOperator.CONV_2D,schema.BuiltinOperator.DEPTHWISE_CONV_2D,schema.BuiltinOperator.FULLY_CONNECTED]:
   ins=list(op.InputsAsNumpy())
   if len(ins)>1 and ins[1]>=0:kernel_ids.add(int(ins[1]))
   if len(ins)>2 and ins[2]>=0:bias_ids.add(int(ins[2]))
 active=[r for r in rows if not r['constant'] and r['index'] in birth]
 peak=max((sum(r['bytes'] for r in active if birth[r['index']]<=k<=last[r['index']]) for k in range(-1,sg.OperatorsLength()+1)),default=0)
 return {'kernel_tensor_logical_bytes':sum(rows[i]['bytes'] for i in kernel_ids),'bias_tensor_logical_bytes':sum(rows[i]['bytes'] for i in bias_ids),'file_bytes':path.stat().st_size,'constant_buffer_bytes_unique':sum(m.Buffers(i).DataLength() for i in constant_buffers),
         'constant_tensor_logical_bytes':sum(r['bytes'] for r in rows if r['constant']),
         'activation_tensor_sum_bytes':sum(r['bytes'] for r in active),'estimated_live_tensor_peak_bytes':peak,
         'method':'static graph; no allocator alignment, scratch, metadata, workspace, aliasing or delegate buffers', 'tensors':rows}
