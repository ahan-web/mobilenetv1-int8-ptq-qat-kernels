"""Sensitivity summaries from saved validation predictions; never retunes main B/D."""
from analysis_common import M,R,read,put,sha,guard
import numpy as np
import json,csv,hashlib,time,collections
records={}
for p in sorted((M/'calibration/results').glob('[AC]_s*.json')):
 for row in read(p)['rows']:records[(row['reference_role'],row['training_seed'],row['condition'],row['sampling_seed'])]=row
for p in sorted((M/'calibration/probes').glob('*/result.json')):
 row=read(p)
 if row['status']=='PASS_FEASIBILITY':records[(row['reference_role'],row['training_seed'],row['condition'],row['sampling_seed'])]=row
rows=list(records.values());assert rows
ids=np.load(R/'inputs/validation.npy');correct={};reference={};labels=None
for row in rows:
 guard();assert sha(M/row['file'])==row['sha256'];z=np.load(M/row['predictions_file'],allow_pickle=False);ref=np.load(M/row['reference_predictions'],allow_pickle=False)
 if labels is None:labels=z['labels']
 assert np.array_equal(z['ids'],ids) and np.array_equal(ref['ids'],ids) and np.array_equal(z['labels'],labels) and np.array_equal(ref['labels'],labels)
 q=z['predictions']==labels;f=ref['predictions']==labels;assert int(q.sum())==row['correct'] and int(f.sum())==row['reference_correct']
 key=(row['reference_role'],row['training_seed'],row['condition'],row['sampling_seed']);correct[key]=q.astype(float);reference[key]=f.astype(float)
groups=collections.defaultdict(list)
for row in rows:groups[(row['reference_role'],row['condition'])].append(row)
summary=[];variance=[];vectors=[];numerators=[];vindex={}
def add_vector(v):
 num=np.rint(v*2520).astype(np.int16);assert np.allclose(v,num/2520,rtol=0,atol=1e-14);digest=hashlib.sha256(num.astype('<i2').tobytes()).hexdigest()
 if digest not in vindex:vindex[digest]=len(vectors);vectors.append(num/2520);numerators.append(num)
 return vindex[digest]
for (role,condition),models in sorted(groups.items()):
 keys=[(role,r['training_seed'],condition,r['sampling_seed']) for r in models];mean_q=np.mean([correct[k] for k in keys],axis=0);mean_f=np.mean([reference[k] for k in keys],axis=0);loss=mean_f-mean_q;acc=[r['correct']/50 for r in models];losses=[(r['reference_correct']-r['correct'])/50 for r in models];basekeys=[(role,r['training_seed'],'random_n512',r['sampling_seed']) for r in models];base_available=all(k in correct for k in basekeys);delta=mean_q-np.mean([correct[k] for k in basekeys],axis=0) if base_available else None
 record={'reference_role':role,'condition':condition,'models_observed':len(models),'complete_3x3':len(keys)==9 and len(set(keys))==9,'N':models[0]['N'],'accuracy_mean_pct':sum(r['correct'] for r in models)/(len(models)*50),'accuracy_min_pct':min(acc),'accuracy_max_pct':max(acc),'own_loss_mean_pp':sum(r['reference_correct']-r['correct'] for r in models)/(len(models)*50),'own_loss_min_pp':min(losses),'own_loss_max_pp':max(losses),'accuracy_vector':add_vector(mean_q),'loss_vector':add_vector(loss),'delta_vs_main512_pp':float(np.rint(delta*2520).astype(np.int64).sum()*100/(5000*2520)) if delta is not None else None,'delta_vector':add_vector(delta) if delta is not None else None,'range_method':models[0]['range_method']}
 summary.append(record)
 for seed in sorted({r['training_seed'] for r in models}):
  members=[r for r in models if r['training_seed']==seed];values=np.array([r['correct'] for r in members]);lossvals=np.array([r['reference_correct']-r['correct'] for r in members]);variance.append({'reference_role':role,'condition':condition,'training_seed':seed,'sampling_repeats':len(members),'accuracy_variance_pp2_ddof0':float(np.var(values)/2500) if len(values)>1 else None,'accuracy_std_pp_ddof0':float(np.std(values)/50) if len(values)>1 else None,'loss_variance_pp2_ddof0':float(np.var(lossvals)/2500) if len(lossvals)>1 else None,'scope':'descriptive over observed sampling seeds, not population variance estimate'})
rng=np.random.default_rng(20261013);boots=np.empty((len(vectors),10000));stream=hashlib.sha256();start=time.perf_counter()
for first in range(0,10000,100):
 guard();indices=rng.integers(0,5000,size=(100,5000));stream.update(indices.astype('<i8').tobytes())
 for i,num in enumerate(numerators):boots[i,first:first+100]=num[indices].sum(axis=1,dtype=np.int64)*100/(5000*2520)
 if first%1000==0:print('CALIBRATION_BOOTSTRAP',first,10000,flush=True)
for row in summary:
 for prefix,key in [('accuracy','accuracy_vector'),('own_loss','loss_vector'),('delta_vs_main512','delta_vector')]:
  if row[key] is not None:low,high=np.quantile(boots[row[key]],[.025,.975],method='linear');row[prefix+'_CI_low']=float(low);row[prefix+'_CI_high']=float(high)
  else:row[prefix+'_CI_low']=row[prefix+'_CI_high']=None
out=M/'calibration/results'
for name,data in [('summary',summary),('sampling_variance',variance)]:
 with (out/f'{name}.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
np.savez_compressed(out/'bootstrap_distributions.npz',values=boots);np.savez_compressed(out/'paired_vectors.npz',values=np.asarray(vectors),numerators=np.asarray(numerators),denominator=2520);put(out/'catalogue.json',rows)
put(out/'statistics_complete.json',{'status':'COMPLETE','models':len(rows),'groups':len(summary),'complete3x3groups':sum(r['complete_3x3'] for r in summary),'unique_vectors':len(vectors),'resamples':10000,'seed':20261013,'shared_image_stream_sha256':stream.hexdigest(),'seconds':time.perf_counter()-start,'test_used':False,'main_calibration_not_changed':True,'scope':'paired-image conditional intervals for fixed models/calibration draws; sampling variance separately descriptive; no tuning or equivalence claim'})
print('CALIBRATION_STATISTICS_COMPLETE',len(rows),flush=True)
