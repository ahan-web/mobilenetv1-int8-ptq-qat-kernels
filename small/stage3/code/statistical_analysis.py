"""Fixed-image paired bootstrap and exact McNemar; no model execution or selection."""
import argparse, csv, hashlib, json, time
from pathlib import Path
import numpy as np
import scipy
from scipy.stats import binomtest
from common import ROOT, STAGE, PROTOCOL, read, write, sha, guard
from catalogue import model_set

PAIRS=[('B','A'),('D','C'),('E','E_shadow'),('E','D'),('B','D'),('B','E'),('C','A')]
protocol_sha=sha(PROTOCOL)

def majority(predictions):
    array=np.asarray(predictions)
    counts=np.sum(array[:,:,None]==np.arange(10)[None,None,:],axis=0)
    return counts.argmax(axis=1)  # Explicit lowest-class-ID tie rule.

def run(split):
    start=time.time();guard(protocol_sha)
    assert np.__version__=='1.26.4' and scipy.__version__=='1.12.0'
    if split=='validation':
        catalogue=read(STAGE/'results/catalogue.json');sets={ep:model_set(ep,catalogue) for ep in [5,10,20]};n=5000
    else:
        assert (STAGE/'official_test/COMPLETE.json').exists()
        freeze=read(STAGE/'spec/official_model_freeze.json');sets={freeze['selected_epochs']:read(STAGE/'official_test/model_results.json')};n=10000
    destination=STAGE/f'results/statistics_{split}';destination.mkdir(exist_ok=False)
    predictions={};labels=None;image_ids=None
    for models in sets.values():
        for model in models:
            path=ROOT/model['predictions_file']
            if str(path) not in predictions:
                data=np.load(path,allow_pickle=False)
                if labels is None:labels=data['labels'];image_ids=data['image_ids']
                assert np.array_equal(labels,data['labels']) and np.array_equal(image_ids,data['image_ids'])
                assert len(labels)==n and int(np.sum(data['predictions']==labels))==model['correct']
                predictions[str(path)]=data['predictions']
    vectors=[];vector_index={};rows=[]
    def add(epoch,scope,seed,sampling,left_role,right_role,left_models,right_models,ensemble=False):
        left_predictions=[predictions[str(ROOT/r['predictions_file'])] for r in left_models]
        right_predictions=[predictions[str(ROOT/r['predictions_file'])] for r in right_models]
        if ensemble:
            left=(majority(left_predictions)==labels).astype(float);right=(majority(right_predictions)==labels).astype(float)
        else:
            left=np.mean(np.asarray(left_predictions)==labels,axis=0);right=np.mean(np.asarray(right_predictions)==labels,axis=0)
        vector=left-right;digest=hashlib.sha256(vector.astype('<f8').tobytes()).hexdigest()
        if digest not in vector_index:vector_index[digest]=len(vectors);vectors.append(vector)
        row={'split':split,'epochs':epoch,'scope':scope,'training_seed':seed,'sampling_seed':sampling,'comparison':left_role+'-'+right_role,'difference_pp':float(vector.mean()*100),'paired_images':n,'bootstrap_resamples':10000,'bootstrap_seed':20261013,'vector_index':vector_index[digest],'left_model_files':json.dumps([r['file'] for r in left_models]),'right_model_files':json.dumps([r['file'] for r in right_models]),'mcnemar_p':None,'left_only_correct':None,'right_only_correct':None,'discordant_images':None,'holm_family':None,'holm_adjusted_p':None,'holm_family_size':None,'mcnemar_applies_to':'ensemble_predictions' if ensemble else 'single_model_predictions' if scope=='individual' else 'not_applicable_to_fractional_mean_correctness'}
        if scope=='individual' or ensemble:
            assert set(np.unique(vector))<={-1.,0.,1.}
            pos=int(np.sum(vector==1));neg=int(np.sum(vector==-1));discordant=pos+neg
            row.update(left_only_correct=pos,right_only_correct=neg,discordant_images=discordant,mcnemar_p=1. if discordant==0 else float(binomtest(pos,discordant,.5,alternative='two-sided').pvalue),holm_family=f'{split}_e{epoch}_'+('ensemble28' if ensemble else 'individual57'))
        rows.append(row)
    for epoch,models in sets.items():
        for seed in [0,1,2]:
            by_role={role:[r for r in models if r['role']==role and r['training_seed']==seed] for role in ['A','B','C','D','E_shadow','E']}
            for left,right in PAIRS:
                samples=[None] if (left,right)==('C','A') else [0,1,2]
                for sampling in samples:
                    lm=[r for r in by_role[left] if r['sampling_seed'] is None or r['sampling_seed']==sampling]
                    rm=[r for r in by_role[right] if r['sampling_seed'] is None or r['sampling_seed']==sampling]
                    assert len(lm)==len(rm)==1
                    add(epoch,'individual',seed,sampling,left,right,lm,rm)
                add(epoch,'seed_mean',seed,None,left,right,by_role[left],by_role[right])
                add(epoch,'seed_ensemble',seed,None,left,right,by_role[left],by_role[right],True)
        for left,right in PAIRS:
            lm=[r for r in models if r['role']==left];rm=[r for r in models if r['role']==right]
            add(epoch,'integrated_mean','ALL',None,left,right,lm,rm)
            add(epoch,'integrated_ensemble','ALL',None,left,right,lm,rm,True)
    # The same resampled image IDs are shared by every vector in this invocation.
    # This reproduces the old batch100 default_rng(20261013).integers algorithm.
    rng=np.random.default_rng(20261013);boots=np.empty((len(vectors),10000),dtype=np.float64);stream=hashlib.sha256()
    for first in range(0,10000,100):
        guard(protocol_sha);indices=rng.integers(0,n,size=(100,n));stream.update(indices.astype('<i8').tobytes())
        for index,vector in enumerate(vectors):boots[index,first:first+100]=100*vector[indices].mean(axis=1)
        if first%1000==0:print('BOOTSTRAP',split,first,'/10000','unique_vectors',len(vectors),flush=True)
    for row in rows:
        low,high=np.quantile(boots[row['vector_index']],[.025,.975]);row.update(CI_low_pp=float(low),CI_high_pp=float(high),CI_excludes_zero=bool(low>0 or high<0))
    for family in sorted({r['holm_family'] for r in rows if r['holm_family']}):
        selected=[r for r in rows if r['holm_family']==family];m=len(selected)
        assert m==(28 if family.endswith('ensemble28') else 57)
        order=sorted(range(m),key=lambda i:selected[i]['mcnemar_p']);running=0.
        for rank,index in enumerate(order):
            running=max(running,(m-rank)*selected[index]['mcnemar_p']);selected[index]['holm_adjusted_p']=min(1.,running);selected[index]['holm_family_size']=m
    for row in rows:
        row['McNemar_Holm_reject_0p05']=row['holm_adjusted_p']<.05 if row['holm_adjusted_p'] is not None else None
        row['interpretation_scope']='primary_e10_validation' if split=='validation' and row['epochs']==10 else 'exploratory_validation' if split=='validation' else 'frozen_final_test'
    with (destination/'paired_comparisons.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    np.savez_compressed(destination/'bootstrap_distributions.npz',values=boots)
    write(destination/'summary.json',{'status':'COMPLETE','split':split,'epochs':list(sets),'rows':len(rows),'unique_vectors':len(vectors),'images':n,'resamples':10000,'seed':20261013,'shared_resampled_index_stream_sha256':stream.hexdigest(),'analysis_seconds':time.time()-start,'integrated_mean':[r for r in rows if r['scope']=='integrated_mean'],'integrated_ensemble':[r for r in rows if r['scope']=='integrated_ensemble'],'scope':'Fixed models and split. Image pairing shared across seeds/sampling. Majority-vote McNemar is a separate estimand from mean accuracy. No pooled independent-image claim, no equivalence claim.'})
    print('STATISTICS_COMPLETE',split,len(rows),flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--split',choices=['validation','test'],required=True);args=parser.parse_args();run(args.split)
