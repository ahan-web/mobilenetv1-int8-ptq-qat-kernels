from common import *
setup(False)
from analysis_lib import *
weights=bootstrap_weights();labels=np.load(ROOT/'inputs/labels.npy');y=labels[640:];acc=[];local=[];rankrows=[];conditions=[];checks=[];criterion=[];optional=[]
logit_mode='XNNPACK_logits' if KERNEL=='xnn' else 'builtin_logits'
for mode in [logit_mode,'original_saved_probability']:
    pred={}
    for seed in range(3):
      for role in ['A','B','C','D','E_shadow','E']:
        if mode==logit_mode:pred[seed,role]=load(seed,role,'fc').argmax(1)
        else:
            r=next(r for r in read(MAIN/'results/selected_models.json') if r['training_seed']==seed and r['role']==role and r['sampling_seed'] in [None,0]);p=np.load(MAIN/r['predictions_file']);assert np.array_equal(p['ids'],np.load(ROOT/'inputs/validation5000.npy'));pred[seed,role]=p['predictions']
    for r1,r0 in [('E','B'),('E','D'),('E','E_shadow')]:
        ds=[]
        for seed in range(3):
            d=100*((pred[seed,r1]==y).astype(float)-(pred[seed,r0]==y).astype(float));ds.append(d);lo,hi=ci(d,weights)
            acc.append({'kernel':mode,'seed':seed,'comparison':r1+'-'+r0,'difference_pp':float(d.mean()),'low':lo,'high':hi})
        d=np.mean(ds,axis=0);lo,hi=ci(d,weights);acc.append({'kernel':mode,'seed':'fixed_three_mean','comparison':r1+'-'+r0,'difference_pp':float(d.mean()),'low':lo,'high':hi})
for seed in range(3):
  for role,ref in REF.items():
    w,b=suffix(seed,ref)
    for split,sl in SPLITS.items():
      if split=='calibration':continue
      a=load(seed,ref,'fc',split);q=load(seed,role,'fc',split);yy=labels[sl];s,z=grid(seed,role,'fc');r=quant(a,s,z,False);c=quant(a,s,z);er=r-a;ec=c-r;remaining=q-c;total=q-a;orig=margin(a);p0=a.argmax(1)
      row={'seed':seed,'role':role,'split':split,'local_clipping_MSE_increment':float(np.mean((c-a)**2)-np.mean(er**2)),'clip_vector_MSE_to_observed_MSE':float(np.mean(ec**2)/np.mean(total**2)),'clip_increment_to_observed_MSE':float((np.mean((c-a)**2)-np.mean(er**2))/np.mean(total**2)),'clip_vs_round_only_flip_count':int((c.argmax(1)!=r.argmax(1)).sum()),'clip_vs_round_only_delta_CE':float(np.mean(ce(c,yy)-ce(r,yy))),'reference_outside_elements':int(((a<(-128-z)*s)|(a>(127-z)*s)).sum()),'rounded_codes_clipped_elements':int(np.count_nonzero(ec)),'actual_INT8_lower_endpoint_elements':int((q==(-128-z)*s).sum()),'actual_INT8_upper_endpoint_elements':int((q==(127-z)*s).sum())}
      if split=='validation':
        lo,hi=ci(ce(c,yy)-ce(r,yy),weights);row.update(clip_vs_round_only_CE_low=lo,clip_vs_round_only_CE_high=hi)
      local.append(row)
      gam=margin(a);edges=np.unique(np.quantile(gam,np.linspace(0,1,6)));groups=np.searchsorted(edges[1:-1],gam,side='right');ranks=np.argsort(np.argsort(-a,axis=1),axis=1)+1
      for side,mask,proxy in [('lower',r<(-128-z)*s,a<(-128-z)*s),('upper',r>(127-z)*s,a>(127-z)*s)]:
        for j in range(max(1,len(edges)-1)):
          take=groups==j;winner=np.arange(10)[None,:]==p0[take,None];mg=mask[take]
          rankrows.append({'seed':seed,'role':role,'split':split,'side':side,'margin_bin':j,'photos':int(take.sum()),'reference_outside_elements':int(proxy[take].sum()),'local_clipped_elements':int(mg.sum()),'local_clipped_photos':int(mg.any(1).sum()),'local_clipped_winner_elements':int((mg&winner).sum()),'local_clipped_nonwinner_elements':int((mg&~winner).sum()),'rank_histogram':json.dumps(np.bincount(ranks[take][mg],minlength=11)[1:].tolist()),'margin_lower':float(edges[j]),'margin_upper':float(edges[min(j+1,len(edges)-1)])})
      if split=='validation':
        cond={'round_only':r,'round_clip':c}
        if role=='E':
            for peer in ['B','D']:
                ps,pz=grid(seed,peer,'fc');cond['range_from_'+peer]=quant(a,ps,pz)
        for name,zz in cond.items():
            m=metrics(a,zz,yy);keys=['delta_CE','delta_accuracy_pp','flip'];matrix=np.column_stack([m[k] for k in keys]);lohi=np.asarray(ci(matrix,weights));ro={'seed':seed,'role':role,'condition':name}
            for i,k in enumerate(keys):ro[k]=float(matrix[:,i].mean());ro[k+'_CI_low']=float(lohi[0,i]);ro[k+'_CI_high']=float(lohi[1,i])
            conditions.append(ro)
        m=metrics(a,q,yy);energytotal=float(np.mean(total*total));criterion.append({'seed':seed,'role':role,'MSE':energytotal,'mean_T1_per_MSE':float(m['T1'].mean()/energytotal),'mean_delta_CE_per_MSE':float(m['delta_CE'].mean()/energytotal),'mean_abs_T1_per_MSE':float(abs(m['T1']).mean()/energytotal),'common_logit_MSE_fraction':float(m['common_error_MSE'].mean()/energytotal)})
    # PW mean relation independently reconstructed from calibration tensor outputs.
    ac=load(seed,ref,'pw','calibration');qc=load(seed,role,'pw','calibration');ag=load(seed,ref,'gap','calibration');qg=load(seed,role,'gap','calibration');mp=(qc-ac).mean((0,1,2));mg=(qg-ag).mean(0)
    quantgapmean=(qg-qc.mean((1,2))).mean(0);floatgapmean=(ag-ac.mean((1,2))).mean(0)
    residual=(mg-mp)-(quantgapmean-floatgapmean);assert abs(residual).max()<1e-12
    checks.append({'seed':seed,'role':role,'kind':'independent_PW_GAP_mean_relation','max_error':float(abs(residual).max()),'FP32_mean_reduction_difference':float(abs(floatgapmean).max()),'pass':True})
    del ac,qc
# Direct second derivative check and exactly representable rounding ties.
ties=np.array([-2.5,-1.5,-.5,.5,1.5,2.5]);assert np.array_equal(np.rint(ties),[-2,-2,0,0,2,2])
checks.append({'kind':'exact_binary_half_even_ties','pass':True,'inputs':json.dumps(ties.tolist()),'outputs':json.dumps(np.rint(ties).tolist())})
for name,rs in [('kernel_specific_accuracy_comparisons',acc),('local_clipping_direct_effect',local),('local_clipped_element_ranks',rankrows),('local_condition_CI',conditions),('loss_direction_per_error_energy',criterion),('independent_extra_checks',checks)]:csvout(ROOT/'results'/f'{name}.csv',rs)
put(ROOT/'results/supplement.json',{'completed':now(),'all_checks_pass':all(r['pass'] for r in checks),'scope':'Clarify kernel-specific accuracy, local clipping vs outside-range proxies, paired local CIs, and independent algebra checks; no new models or intervention selection.','test_used':False})
status('수치 검토 보완 완료: 커널별 정확도·국소 클리핑 직접 효과·독립 항등식 검산.')
