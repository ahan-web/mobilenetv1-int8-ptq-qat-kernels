from common import *
setup(False)
from analysis_lib import *
math_checks();weights=bootstrap_weights();labels=np.load(ROOT/'inputs/labels.npy');own=[];cross=[];fpchange=[];agreement=[];replays=[];local=[];clipped_rows=[];common=[];perphoto={};localmetrics={};spatial=[]
old=list(csv.DictReader((MAIN/'diagnostics/layer_errors.csv').open()));selected=read(MAIN/'results/selected_models.json')
for seed in range(3):
  for role,ref in REF.items():
    w,b=suffix(seed,ref)
    for split,sl in SPLITS.items():
      y=labels[sl];z0=load(seed,ref,'fc',split);zq=load(seed,role,'fc',split)
      for site in SITES:
        a=load(seed,ref,site,split);q=load(seed,role,site,split);e=q-a;s,z=grid(seed,role,site)
        row={'seed':seed,'role':role,'reference':ref,'split':split,'site':site,**energy(a,q),'outside_elements':int(((a<(-128-z)*s)|(a>(127-z)*s)).sum()),'elements':a.size,'scale':s,'zero_point':z}
        own.append(row)
        if split=='diagnostic':
            key={'fc':'FULLY_CONNECTED/1/0','gap':'MEAN/1/0','pw':'CONV_2D/14/0'}[site]
            r=next(r for r in old if r['seed']==str(seed) and r['sampling_seed']=='0' and r['path']==role and r['layer_key']==key)
            row['old_MSE']=float(r['MSE']);row['old_MSE_difference']=row['MSE']-float(r['MSE'])
            if KERNEL=='builtin':
                assert np.isclose(row['MSE'],float(r['MSE']),rtol=1e-5,atol=1e-10),row
            else:row['comparison_scope']='XNNPACK vs historical builtin diagnostic; equality is not required'
        zr=replay(a,site,w,b);ok=np.allclose(zr,z0,atol=1e-4,rtol=1e-5)
        replays.append({'seed':seed,'role':role,'split':split,'site':site,'max_abs_FP32_replay_error':float(abs(zr-z0).max()),'pass':bool(ok)})
        assert ok,replays[-1]
        if split=='validation':
            perphoto[f'{seed}_{role}_{site}_error']=mse_photo(e);perphoto[f'{seed}_{role}_{site}_signal']=mse_photo(a)
            for other in ['A','C','E_shadow']:
                ar=load(seed,other,site,split);cross.append({'seed':seed,'INT8':role,'reference':other,'site':site,'own_reference':other==ref,**energy(ar,q)})
        del a,q,e
      # Full logits and probability-code argmax; saved validation predictions are only read.
      probs=np.load(directory(seed,role)/'prob.npy',mmap_mode='r')[sl];p0=np.argmax(z0,1);pq=np.argmax(zq,1);pp=probs.argmax(1)
      ties=np.sum(probs==probs.max(1,keepdims=True),axis=1)>1
      ar={'seed':seed,'role':role,'split':split,'logit_vs_probability_disagreements':int((pq!=pp).sum()),'probability_top_ties':int(ties.sum()),'logit_accuracy_percent':float(np.mean(pq==y)*100),'probability_accuracy_percent':float(np.mean(pp==y)*100),'self_FP32_logit_accuracy_percent':float(np.mean(p0==y)*100)}
      if split=='validation':
          rr=next(r for r in selected if r['training_seed']==seed and r['role']==role and r['sampling_seed']==0)
          saved=np.load(MAIN/rr['predictions_file']);assert np.array_equal(saved['ids'],np.load(ROOT/'inputs/validation5000.npy'));assert np.array_equal(saved['labels'],y)
          ar['new_probability_vs_saved_disagreements']=int((pp!=saved['predictions']).sum());ar['new_logit_vs_saved_disagreements']=int((pq!=saved['predictions']).sum())
          ar['new_probability_vs_saved_agreement']=float(np.mean(pp==saved['predictions']))
      agreement.append(ar)
      err=zq-z0;cm=err.mean(1,keepdims=True);relative=err-cm
      common.append({'seed':seed,'role':role,'split':split,'total_MSE':float(np.mean(err*err)),'common_MSE':float(np.mean(cm*cm)),'relative_MSE':float(np.mean(relative*relative)),'identity_error':float(np.mean(err*err)-np.mean(cm*cm)-np.mean(relative*relative)),'flip_count':int((pq!=p0).sum()),'safe_margin_count':int((margin(z0)>2*np.max(abs(relative),1)).sum())})
      # Exact local rounding/clipping decomposition at the floating-reference logits.
      if split in ['diagnostic','validation']:
        s,z=grid(seed,role,'fc');rounded=quant(z0,s,z,False);clipped=quant(z0,s,z,True);er=rounded-z0;ec=clipped-rounded;el=clipped-z0;remaining=zq-clipped
        conds={'round_only':rounded,'round_clip':clipped}
        if role=='E':
            for peer in ['B','D']:
                ps,pz=grid(seed,peer,'fc');conds['range_from_'+peer]=quant(z0,ps,pz)
        for name,zz in conds.items():
            mm=metrics(z0,zz,y)
            local.append({'seed':seed,'role':role,'split':split,'condition':name,**energy(z0,zz),'delta_CE':float(mm['delta_CE'].mean()),'accuracy_percent':100*float(mm['accuracy'].mean()),'flip_count':int(mm['flip'].sum()),'correct_to_wrong':int(mm['correct_to_wrong'].sum()),'wrong_to_correct':int(mm['wrong_to_correct'].sum()),'round_MSE':float(np.mean(er*er)),'clip_increment_MSE':float(np.mean(ec*ec)),'round_clip_cross':float(2*np.mean(er*ec)),'local_round_clip_MSE':float(np.mean(el*el)),'observed_MSE':float(np.mean(err*err)),'remaining_MSE':float(np.mean(remaining*remaining)),'local_remaining_cross':float(2*np.mean(el*remaining))})
            if split=='validation':localmetrics[f'{seed}_{role}_{name}_delta_CE']=mm['delta_CE']
        assert np.isclose(np.mean(el*el),np.mean(er*er)+np.mean(ec*ec)+2*np.mean(er*ec))
        assert np.isclose(np.mean(err*err),np.mean(el*el)+np.mean(remaining*remaining)+2*np.mean(el*remaining))
        gam=margin(z0);edges=np.unique(np.quantile(gam,np.linspace(0,1,6)));groups=np.searchsorted(edges[1:-1],gam,side='right');rank=np.argsort(np.argsort(-z0,axis=1),axis=1)+1
        for side,mask in [('lower',z0<(-128-z)*s),('upper',z0>(127-z)*s)]:
            for group in range(max(1,len(edges)-1)):
                take=groups==group;den=int(take.sum());maskg=mask[take]
                clipped_rows.append({'seed':seed,'role':role,'split':split,'side':side,'margin_bin':group,'bin_left':float(edges[group]),'bin_right':float(edges[min(group+1,len(edges)-1)]),'photos':den,'affected_photos':int(maskg.any(1).sum()),'clipped_elements':int(maskg.sum()),'winner_elements':int((maskg&(rank[take]==1)).sum()),'nonwinner_elements':int((maskg&(rank[take]!=1)).sum()),'upper_endpoint_tie_photos':int(((clipped[take]==(127-z)*s).sum(1)>1).sum()),'lower_endpoint_allclass_tie_photos':int(((clipped[take]==(-128-z)*s).sum(1)==10).sum())})
    status(f'1단계 관찰 분석: 시드 {seed}, {role} 완료')
  for site in SITES:
    for ref,other in [('A','C'),('A','E_shadow'),('C','E_shadow')]:fpchange.append({'seed':seed,'site':site,'reference':ref,'other':other,**energy(load(seed,ref,site),load(seed,other,site))})
# Bootstrap SQNR difference uses identical photo resamples across seeds and paths.
sqnr_ci=[];premise=[]
for seed in range(3):
    row={'seed':seed}
    for role in REF:row[role]=next(r['SQNR_dB'] for r in own if r['seed']==seed and r['role']==role and r['site']=='fc' and r['split']=='validation')
    row['QAT_lower_than_both']=row['E']<min(row['B'],row['D']);premise.append(row)
for site in SITES:
    for peer in ['B','D']:
        bs=[];d=[]
        for seed in range(3):
            def bssq(r):return 10*np.log10((weights@perphoto[f'{seed}_{r}_{site}_signal'])/(weights@perphoto[f'{seed}_{r}_{site}_error']))
            delta=bssq('E')-bssq(peer);bs.append(delta)
            val=next(r['SQNR_dB'] for r in own if r['seed']==seed and r['role']=='E' and r['site']==site and r['split']=='validation')-next(r['SQNR_dB'] for r in own if r['seed']==seed and r['role']==peer and r['site']==site and r['split']=='validation');d.append(val)
            sqnr_ci.append({'seed':seed,'site':site,'comparison':'E-'+peer,'difference_dB':val,'low':float(np.quantile(delta,.025)),'high':float(np.quantile(delta,.975))})
        bs=np.mean(bs,axis=0);sqnr_ci.append({'seed':'fixed_three_mean','site':site,'comparison':'E-'+peer,'difference_dB':float(np.mean(d)),'low':float(np.quantile(bs,.025)),'high':float(np.quantile(bs,.975))})
for name,rows in [('own_errors',own),('common_reference_cross',cross),('FP32_function_changes',fpchange),('prediction_agreement',agreement),('FP32_replay_checks',replays),('local_quantization',local),('clipped_rank_margin',clipped_rows),('logit_common_relative',common),('SQNR_difference_CI',sqnr_ci)]:csvout(ROOT/'results'/f'{name}.csv',rows)
np.savez_compressed(ROOT/'results/stage1_photo_statistics.npz',**perphoto,**localmetrics)
put(ROOT/'results/stage1.json',{'completed':now(),'premise_by_seed':premise,'all_three_premise':all(r['QAT_lower_than_both'] for r in premise),'replay_checks':len(replays),'replay_all_pass':all(r['pass'] for r in replays),'interpretation':'Validation-only premise, fixed selected models and calibration sampling seed 0; historical test effect is not the target.','test_used':False})
status(' 출력 재생·검증 전제·국소 분해 완료.')
