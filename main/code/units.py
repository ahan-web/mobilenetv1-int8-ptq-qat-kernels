"""Read every TFLite tensor and operation; write quantization metadata."""
import csv,json,hashlib,collections
from pathlib import Path
import numpy as np
from tensorflow.lite.python import schema_py_generated as sc

def inspect(path,out):
 raw=path.read_bytes();model=sc.Model.GetRootAsModel(raw,0)
 types={v:k for k,v in vars(sc.TensorType).items() if isinstance(v,int)}
 ops={v:k for k,v in vars(sc.BuiltinOperator).items() if isinstance(v,int)}
 tensors=[];operations=[];weighted=[];floats=[]
 for si in range(model.SubgraphsLength()):
  g=model.Subgraphs(si);local={};roles={};counts=collections.Counter()
  for oi in range(g.OperatorsLength()):
   op=g.Operators(oi);code=model.OperatorCodes(op.OpcodeIndex());kind=ops[max(code.BuiltinCode(),code.DeprecatedBuiltinCode())]
   ins=[int(x) for x in op.InputsAsNumpy()];outs=[int(x) for x in op.OutputsAsNumpy()];counts[kind]+=1
   key=f'{si}/{kind}/{counts[kind]}'
   row={'subgraph':si,'index':oi,'key':key,'op':kind,'version':code.Version(),'inputs':ins,'outputs':outs};operations.append(row)
   if kind in ['CONV_2D','DEPTHWISE_CONV_2D','FULLY_CONNECTED']:
    roles[ins[1]]='weight'
    if len(ins)>2 and ins[2]>=0:roles[ins[2]]='bias'
    weighted.append(row)
  for ti in range(g.TensorsLength()):
   t=g.Tensors(ti);q=t.Quantization();scales=[float(q.Scale(j)) for j in range(q.ScaleLength())] if q else [];zeros=[int(q.ZeroPoint(j)) for j in range(q.ZeroPointLength())] if q else []
   shape=[int(x) for x in t.ShapeAsNumpy()];b=model.Buffers(t.Buffer());role=roles.get(ti,'activation' if scales else 'unquantized_auxiliary')
   row={'subgraph':si,'tensor':ti,'name':t.Name().decode(),'dtype':types[t.Type()],'shape':shape,'role':role,'scale_count':len(scales),'scales':scales,'zero_points':zeros,'axis':int(q.QuantizedDimension()) if q else None,'unit':'per_axis' if len(scales)>1 else 'per_tensor' if scales else 'none','constant_bytes':b.DataLength()}
   if role=='weight' and t.Type()==sc.TensorType.INT8 and b.DataLength():
    a=np.frombuffer(bytes(b.DataAsNumpy()),np.int8);row.update(observed_weight_min=int(a.min()),observed_weight_max=int(a.max()))
   tensors.append(row);local[ti]=row
  for row in operations:
   if row['subgraph']!=si:continue
   bad=[i for i in row['inputs']+row['outputs'] if i>=0 and local[i]['dtype'] in ['FLOAT16','FLOAT32','FLOAT64']]
   if bad:floats.append({'op':row['key'],'tensors':bad})
  for row in weighted:
   if row['subgraph']!=si:continue
   row['input']=local[row['inputs'][0]];row['weight']=local[row['inputs'][1]];row['output']=local[row['outputs'][0]]
   row['bias']=local[row['inputs'][2]] if len(row['inputs'])>2 and row['inputs'][2]>=0 else None
   if row['bias'] and row['input']['scale_count']==1:
    expected=np.asarray(row['weight']['scales'])*row['input']['scales'][0];actual=np.asarray(row['bias']['scales']);row['bias_scale_product_matches']=bool(expected.shape==actual.shape and np.allclose(expected,actual,rtol=2e-5,atol=0))
 report={'source':path.name,'sha256':hashlib.sha256(raw).hexdigest(),'file_bytes':len(raw),'subgraphs':model.SubgraphsLength(),'tensors':tensors,'operators':operations,'weighted_ops':weighted,'float_operations':floats,'operator_counts':dict(collections.Counter(x['op'] for x in operations))}
 out.mkdir(parents=True,exist_ok=True);(out/'units.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
 fields=['subgraph','tensor','name','role','dtype','shape','unit','scale_count','axis','zero_points','scales']
 with (out/'tensors.csv').open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows({k:json.dumps(r[k],ensure_ascii=False) if isinstance(r[k],list) else r[k] for k in fields} for r in tensors)
 return report

def compare(a,b):
 diffs=[];matched=[];aw={r['key']:r for r in a['weighted_ops']};bw={r['key']:r for r in b['weighted_ops']}
 for key in sorted(set(aw)|set(bw)):
  if key not in aw or key not in bw:diffs.append({'key':key,'reason':'weighted operator missing'});continue
  left,right=aw[key],bw[key]
  for role in ['weight','bias','input','output']:
   x,y=left[role],right[role]
   if x is None or y is None:
    if x!=y:diffs.append({'key':key,'role':role,'reason':'one tensor missing'})
    continue
   fields=['dtype','shape','scale_count','unit']+(['axis'] if x['scale_count']>1 or y['scale_count']>1 else [])
   mismatch={f:[x[f],y[f]] for f in fields if x[f]!=y[f]}
   if role in ['weight','bias'] and (any(x['zero_points']) or any(y['zero_points'])):mismatch['nonzero_weight_or_bias_zero_point']=[x['zero_points'],y['zero_points']]
   if mismatch:diffs.append({'key':key,'role':role,'different':mismatch})
   matched.append({'key':key,'role':role,'same_unit':not mismatch})
 activation_checks=[]
 for label,r in [('left',a),('right',b)]:
  acts=[x for x in r['tensors'] if x['role']=='activation' and x['scale_count']]
  ok=all(x['dtype']=='INT8' and x['scale_count']==1 and len(x['zero_points'])==1 and -128<=x['zero_points'][0]<=127 for x in acts)
  activation_checks.append({'side':label,'quantized_activation_tensors':len(acts),'all_int8_per_tensor':ok})
  if not ok:diffs.append({'side':label,'reason':'activation dtype or unit mismatch'})
  if r['float_operations']:diffs.append({'side':label,'reason':'float operation present'})
 return {'all_units_match':not diffs,'weighted_ops_each':[len(aw),len(bw)],'matched_roles':matched,'differences':diffs,'all_quantized_activation_checks':activation_checks,'numeric_scales_and_activation_zero_points_not_forced_equal':True,'operator_counts_each':[a['operator_counts'],b['operator_counts']]}
