import argparse,json,time,csv
from runtime import M,R,setup,configure,guard
p=argparse.ArgumentParser();p.add_argument('--seed',type=int,choices=[0,1,2],required=True);p.add_argument('--role',choices=['A','C'],required=True);p.add_argument('--conditions',nargs='+',required=True);a=p.parse_args();setup(False)
import tensorflow as tf
import numpy as np
from core import atomic_json as put,sha
from units import inspect,compare
from memory_estimate import static_footprint
from diagnostic_helpers import pair_diagnostics
import data_helpers as data
configure(tf);data.guard=guard;read=lambda p:json.loads(p.read_text());S=read(M/'spec/frozen.json')
assert (M/'results/selected_models.json').exists();models=read(M/'results/selected_models.json');ep=read(M/'results/selection.json')['selected_epochs'];images,labels,tr,val=data.load_data();diagnostic=np.load(M/'calibration/inputs/diagnostic128.npy');dx=data.normalize(images[diagnostic]);reference=next(r for r in models if r['role']==a.role and r['training_seed']==a.seed)
if a.role=='A':source=R/S['baseline_reuse'][str(a.seed)]['model'] if a.seed in [0,1] else M/'runs'/f'A_s{a.seed}'/'best.keras'
else:source=M/'runs'/f'e{ep}'/f's{a.seed}'/'ordinary/last.keras'
net=tf.keras.models.load_model(source,compile=False);gold=read(M/'spec/units.json');label='_'.join(a.conditions);report_path=M/'calibration/results'/f'{a.role}_s{a.seed}_{label}.json';assert not report_path.exists();rows=[]
for condition in a.conditions:
 assert condition in ['random_n128','random_n256','random_n512','random_n1024','random_n2048','balanced_n512']
 for sampling in [0,1,2]:
  guard();input_path=M/'calibration/inputs'/f'{condition}_s{sampling}.npy';ids=np.load(input_path);assert set(ids)<=set(tr) and not set(ids)&set(val);out=M/'calibration/models'/f'{a.role}_s{a.seed}'/f'{condition}_p{sampling}';out.mkdir(parents=True,exist_ok=False);t=time.perf_counter()
  reused=condition=='random_n512'
  if reused:
   original=next(r for r in models if r['role']==('B' if a.role=='A' else 'D') and r['training_seed']==a.seed and r['sampling_seed']==sampling);path=M/original['file'];assert sha(path)==original['sha256'];assert np.array_equal(ids,np.load(M/'inputs'/f'representative_s{sampling}.npy'));ev={k:original[k] for k in ['correct','samples','accuracy_percent']};prediction_path=M/original['predictions_file'];conversion=0.;calls=len(ids)
  else:
   reps=data.normalize(images[ids]);seen=[]
   def representative():
    for im in reps:seen.append(1);yield [im[None]]
   c=tf.lite.TFLiteConverter.from_keras_model(net);c.optimizations=[tf.lite.Optimize.DEFAULT];c.representative_dataset=representative;c.target_spec.supported_ops=[tf.lite.OpsSet.TFLITE_BUILTINS_INT8];c.inference_input_type=tf.int8;c.inference_output_type=tf.int8;c._experimental_disable_per_channel_quantization_for_dense_layers=True;start=time.perf_counter();path=out/'INT8.tflite';path.write_bytes(c.convert());conversion=time.perf_counter()-start;calls=len(seen);assert calls==len(ids);ev=data.evaluate(path,data.normalize(images[val]),labels[val],val);prediction_path=path.with_suffix('.predictions.npz')
  unit=inspect(path,out/'units');match=compare(unit,gold);put(out/'unit_check.json',match);assert match['all_units_match'] and all(r['bias_scale_product_matches'] for r in unit['weighted_ops']);footprint=static_footprint(path);put(out/'memory.json',footprint)
  layers,missing=pair_diagnostics(M/reference['file'],path,dx)
  with (out/'layer_diagnostics.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(layers[0]));w.writeheader();w.writerows(layers)
  put(out/'unmatched_layers.json',missing)
  row={'reference_role':a.role,'training_seed':a.seed,'sampling_seed':sampling,'condition':condition,'range_method':'minmax','N':len(ids),'source_model_sha256':sha(source),'representative_ids_sha256':sha(input_path),'reference_file':reference['file'],'reference_predictions':reference['predictions_file'],'reference_correct':reference['correct'],'file':str(path.relative_to(M)),'sha256':sha(path),'predictions_file':str(prediction_path.relative_to(M)),'reused_main512':reused,'unit_match':True,'file_bytes':path.stat().st_size,'static_peak_bytes':footprint['estimated_live_tensor_peak_bytes'],'conversion_seconds_new':conversion,'calibration_samples':calls,'diagnostic128_sha256':sha(M/'calibration/inputs/diagnostic128.npy'),'diagnostic_layer_rows':len(layers),'unmatched_layers':len(missing),'diagnostics_file':str((out/'layer_diagnostics.csv').relative_to(M)),'total_seconds':time.perf_counter()-t,'own_FP32_loss_pp':(reference['correct']-ev['correct'])/50,'test_used':False,**ev};rows.append(row);put(out/'result.json',row);put(report_path,{'status':'RUNNING','rows':rows,'test_used':False});print('CALIBRATION_COMPLETE_MODEL',a.role,a.seed,condition,sampling,row['correct'],flush=True)
put(report_path,{'status':'COMPLETE','rows':rows,'test_used':False});print('CALIBRATION_GROUP_COMPLETE',flush=True)
