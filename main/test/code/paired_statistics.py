"""Shared-image bootstrap and exact paired tests on saved test predictions."""
from pathlib import Path
import json,hashlib
M=Path(__file__).resolve().parents[2];R=M.parent;T=M/'test'
read=lambda p:json.loads(p.read_text())
def put(p,o):p.write_text(json.dumps(o,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def guard():assert sha(M/'spec/selected_model_freeze.json')==read(M/'spec/selected_model_freeze_hash.json')['sha256']
import numpy as np
import scipy
from scipy.stats import binomtest
import csv,json,time,hashlib
assert np.__version__=='1.26.4' and scipy.__version__=='1.15.3'
PAIRS=[('B','A'),('D','C'),('E','E_shadow'),('E','D'),('B','D'),('B','E'),('C','A')]
def majority(predictions):return (np.asarray(predictions)[:,:,None]==np.arange(10)[None,None,:]).sum(axis=0).argmax(axis=1)
catalogue=read(T/'evaluation/results.json')['models'];selection=read(M/'results/selection.json');sets={selection['selected_epochs']:catalogue};predictions={};labels=None;ids=None
for model in catalogue:
 z=np.load(M/model['predictions_file'],allow_pickle=False)
 if labels is None:labels=z['labels'];ids=z['ids']
 assert np.array_equal(labels,z['labels']) and np.array_equal(ids,z['ids']) and len(labels)==10000
 assert int(np.sum(z['predictions']==labels))==model['correct'];predictions[model['file']]=z['predictions']
vectors=[];numerators=[];index={};rows=[]
def add(epoch,scope,seed,sampling,left_role,right_role,lm,rm,ensemble=False):
 lp=[predictions[r['file']] for r in lm];rp=[predictions[r['file']] for r in rm]
 if ensemble:l=(majority(lp)==labels).astype(float);r=(majority(rp)==labels).astype(float)
 else:l=np.mean(np.asarray(lp)==labels,axis=0);r=np.mean(np.asarray(rp)==labels,axis=0)
 v=l-r;num=np.rint(v*9).astype(np.int16);assert np.allclose(v,num/9,rtol=0,atol=1e-14);v=num/9;digest=hashlib.sha256(num.astype('<i2').tobytes()).hexdigest()
 if digest not in index:index[digest]=len(vectors);vectors.append(v);numerators.append(num)
 row={'epochs':epoch,'scope':scope,'training_seed':seed,'sampling_seed':sampling,'comparison':left_role+'-'+right_role,'difference_pp':float(num.sum(dtype=np.int64)*100/(10000*9)),'paired_images':10000,'bootstrap_resamples':10000,'bootstrap_seed':20261013,'vector_index':index[digest],'left_files':json.dumps([r['file'] for r in lm]),'right_files':json.dumps([r['file'] for r in rm]),'mcnemar_p':None,'left_only_correct':None,'right_only_correct':None,'discordant':None,'holm_family':None,'holm_adjusted_p':None,'holm_family_size':None}
 if scope=='individual' or ensemble:
  assert set(np.unique(v))<={-1.,0.,1.};pos=int(np.sum(v==1));neg=int(np.sum(v==-1));n=pos+neg;row.update(left_only_correct=pos,right_only_correct=neg,discordant=n,mcnemar_p=1. if n==0 else float(binomtest(pos,n,.5,alternative='two-sided').pvalue),holm_family=f'e{epoch}_'+('ensemble28' if ensemble else 'individual57'))
 rows.append(row)
for epoch,models in sets.items():
 for seed in [0,1,2]:
  by={role:[r for r in models if r['role']==role and r['training_seed']==seed] for role in ['A','B','C','D','E_shadow','E']}
  for left,right in PAIRS:
   for sampling in ([None] if (left,right)==('C','A') else [0,1,2]):
    lm=[r for r in by[left] if r['sampling_seed'] is None or r['sampling_seed']==sampling];rm=[r for r in by[right] if r['sampling_seed'] is None or r['sampling_seed']==sampling];assert len(lm)==len(rm)==1;add(epoch,'individual',seed,sampling,left,right,lm,rm)
   add(epoch,'seed_mean',seed,None,left,right,by[left],by[right]);add(epoch,'seed_ensemble',seed,None,left,right,by[left],by[right],True)
 for left,right in PAIRS:
  lm=[r for r in models if r['role']==left];rm=[r for r in models if r['role']==right];add(epoch,'integrated_mean','ALL',None,left,right,lm,rm);add(epoch,'integrated_ensemble','ALL',None,left,right,lm,rm,True)
start=time.perf_counter();rng=np.random.default_rng(20261013);boots=np.empty((len(vectors),10000));stream=hashlib.sha256()
for first in range(0,10000,100):
 guard();indices=rng.integers(0,10000,size=(100,10000));stream.update(indices.astype('<i8').tobytes())
 for i,num in enumerate(numerators):boots[i,first:first+100]=num[indices].sum(axis=1,dtype=np.int64)*100/(10000*9)
 if first%1000==0:print('BOOTSTRAP',first,10000,'vectors',len(vectors),flush=True)
for row in rows:
 low,high=np.quantile(boots[row['vector_index']],[.025,.975],method='linear');row.update(CI_low_pp=float(low),CI_high_pp=float(high),CI_excludes_zero=bool(low>0 or high<0))
for family in sorted({r['holm_family'] for r in rows if r['holm_family']}):
 selected=[r for r in rows if r['holm_family']==family];count=len(selected);assert count==(28 if family.endswith('ensemble28') else 57);order=sorted(range(count),key=lambda i:selected[i]['mcnemar_p']);running=0.
 for rank,i in enumerate(order):running=max(running,(count-rank)*selected[i]['mcnemar_p']);selected[i]['holm_adjusted_p']=min(1.,running);selected[i]['holm_family_size']=count
for row in rows:
 row['holm_reject_0p05']=row['holm_adjusted_p']<.05 if row['holm_adjusted_p'] is not None else None;row['interpretation']='frozen_one_shot_official_test' if row['epochs']==selection['selected_epochs'] else 'exploratory_length_validation'
out=T/'statistics';out.mkdir(exist_ok=False)
with (out/'paired_comparisons.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
np.savez_compressed(out/'bootstrap_distributions.npz',values=boots);np.savez_compressed(out/'paired_vectors.npz',values=np.asarray(vectors),numerators=np.asarray(numerators),denominator=9)
put(out/'summary.json',{'status':'COMPLETE','selected_epochs':selection['selected_epochs'],'rows':len(rows),'unique_vectors':len(vectors),'images':10000,'resamples':10000,'seed':20261013,'shared_index_stream_sha256':stream.hexdigest(),'seconds':time.perf_counter()-start,'numpy':np.__version__,'scipy':scipy.__version__,'test_used':True,'integrated_mean':[r for r in rows if r['scope']=='integrated_mean'],'integrated_ensemble':[r for r in rows if r['scope']=='integrated_ensemble'],'scope':'Fixed validation-selected models, one official test; shared-image conditional interval, not seed-population or equivalence proof'})
print('STATISTICS_COMPLETE',len(rows),flush=True)
