from common import *
setup(False)
from analysis_lib import *
PRIOR=BASE/'builtin';weights=bootstrap_weights();labels=np.load(ROOT/'inputs/labels.npy');ids=np.load(ROOT/'inputs/all_ids.npy')
assert (ROOT/'results/replay_margin_audit.json').exists()
def oldload(seed,role,site,split):
    d=PRIOR/'outputs'/f's{seed}_{role}';a=np.load(d/f'{site}.npy',mmap_mode='r')[SPLITS[split]].astype(np.float64)
    if role in REF:
        t=read(d/'meta.json')['sites'][site]['tensor'];a=(a-t['zeros'][0])*t['scales'][0]
    return a
changes=[];summaries=[];margins=[];distribution=[];kerneltests=[];paired=[];statictensors=[]
if '--tables-only' in sys.argv:
    paired=list(csv.DictReader((ROOT/'results/paired_condition_kernel_differences.csv').open()))
    changes=list(csv.DictReader((ROOT/'results/prediction_changes.csv').open()))
else:
    for seed in range(3):
     for role in ['A','B','C','D','E_shadow','E']:
      for split,sl in SPLITS.items():
        old=oldload(seed,role,'fc',split);new=load(seed,role,'fc',split);yp=labels[sl];oldprob=np.load(PRIOR/'outputs'/f's{seed}_{role}/prob.npy',mmap_mode='r')[sl];newprob=np.load(directory(seed,role)/'prob.npy',mmap_mode='r')[sl]
        po=oldprob.argmax(1);pn=newprob.argmax(1);changed=po!=pn;ref=REF.get(role,role);fpo=oldload(seed,ref,'fc',split);fpn=load(seed,ref,'fc',split)
        mo=margin(old);mn=margin(new);mfpo=margin(fpo);mfpn=margin(fpn);signednew=margin(new,old.argmax(1));yr=np.arange(len(yp));dce=ce(new,yp)-ce(old,yp);da=100*((pn==yp).astype(float)-(po==yp).astype(float))
        row={'seed':seed,'role':role,'split':split,'photos':len(yp),'changed_predictions':int(changed.sum()),'builtin_accuracy_percent':float(100*np.mean(po==yp)),'XNNPACK_accuracy_percent':float(100*np.mean(pn==yp)),'accuracy_difference_pp':float(da.mean()),'builtin_logit_CE':float(ce(old,yp).mean()),'XNNPACK_logit_CE':float(ce(new,yp).mean()),'CE_difference':float(dce.mean()),'logit_MSE_between_kernels':float(np.mean((new-old)**2)),'max_abs_logit_difference':float(abs(new-old).max()),'builtin_logit_vs_prob_mismatch':int((old.argmax(1)!=po).sum()),'XNNPACK_logit_vs_prob_mismatch':int((new.argmax(1)!=pn).sum())}
        if split=='validation':
            lohi=np.asarray(ci(np.column_stack([dce,da,changed.astype(float)]),weights))
            for j,key in enumerate(['CE_difference','accuracy_difference_pp','prediction_change_fraction']):row[key+'_CI_low']=float(lohi[0,j]);row[key+'_CI_high']=float(lohi[1,j])
            if role in REF:
                goodold=po==yp;goodnew=pn==yp;n01=int((~goodold&goodnew).sum());n10=int((goodold&~goodnew).sum());n=n01+n10
                kerneltests.append({'seed':seed,'role':role,'builtin_wrong_XNN_correct':n01,'builtin_correct_XNN_wrong':n10,'McNemar_exact_p':float(binomtest(n01,n,.5).pvalue) if n else 1.,'accuracy_difference_pp':float(da.mean()),'exploratory':True})
        summaries.append(row)
        for pos in np.flatnonzero(changed):
            changes.append({'seed':seed,'role':role,'split':split,'split_position':int(pos),'CIFAR_training_file_index':int(ids[sl][pos]),'label':int(yp[pos]),'builtin_prediction':int(po[pos]),'XNNPACK_prediction':int(pn[pos]),'builtin_correct':bool(po[pos]==yp[pos]),'XNNPACK_correct':bool(pn[pos]==yp[pos]),'builtin_logit_margin':float(mo[pos]),'XNNPACK_logit_margin':float(mn[pos]),'builtin_self_FP32_margin':float(mfpo[pos]),'XNNPACK_self_FP32_margin':float(mfpn[pos]),'XNNPACK_signed_margin_of_builtin_logit_winner':float(signednew[pos]),'max_abs_logit_change':float(abs(new[pos]-old[pos]).max()),'builtin_probability_top_tie':int(np.sum(oldprob[pos]==oldprob[pos].max()))>1,'XNNPACK_probability_top_tie':int(np.sum(newprob[pos]==newprob[pos].max()))>1,'CE_change':float(dce[pos])})
        for group,take in [('changed',changed),('unchanged',~changed),('all',np.ones(len(changed),bool))]:
          for label,v in [('builtin_logit',mo),('XNNPACK_logit',mn),('builtin_self_FP32',mfpo),('XNNPACK_self_FP32',mfpn)]:
            a=v[take];r={'seed':seed,'role':role,'split':split,'group':group,'margin_reference':label,'photos':int(take.sum())}
            for name,q in [('min',0),('q25',.25),('median',.5),('q75',.75),('q95',.95),('max',1)]:r[name]=float(np.quantile(a,q)) if len(a) else None
            r['mean']=float(a.mean()) if len(a) else None;r['exact_zero_count']=int((a==0).sum());distribution.append(r)
        # Shared boundaries from the original self-FP32 function: no kernel-specific rebinning in this comparison.
        edges=np.unique(np.quantile(mfpo,np.linspace(0,1,6)));bins=np.searchsorted(edges[1:-1],mfpo,side='right')
        for j in range(max(1,len(edges)-1)):
            take=bins==j;margins.append({'seed':seed,'role':role,'split':split,'bin':j,'photos':int(take.sum()),'changed_predictions':int(changed[take].sum()),'change_fraction':float(changed[take].mean()) if take.any() else None,'lower':float(edges[j]),'upper':float(edges[min(j+1,len(edges)-1)])})
        for site in SITES:
            a=oldload(seed,role,site,split);b=load(seed,role,site,split)
            statictensors.append({'seed':seed,'role':role,'site':site,'split':split,**energy(a,b),'exact_equal_elements':int(np.sum(a==b)),'elements':a.size})
      if role in REF:
        op=np.load(PRIOR/'results/conditions'/f's{seed}_{role}.npz');npk=np.load(ROOT/'results/conditions'/f's{seed}_{role}.npz');assert np.array_equal(op['names'],npk['names'])
        metrics_keys=['delta_CE','accuracy','flip','feature_MSE','T1_error','T12_error']
        for j,name in enumerate(op['names']):
            diff=np.column_stack([npk[k][:,j]-op[k][:,j] for k in metrics_keys]);bounds=np.asarray(ci(diff,weights))
            for z,k in enumerate(metrics_keys):paired.append({'seed':seed,'role':role,'condition':str(name),'metric':k,'builtin':float(op[k][:,j].mean()),'XNNPACK':float(npk[k][:,j].mean()),'difference':float(diff[:,z].mean()),'difference_CI_low':float(bounds[0,z]),'difference_CI_high':float(bounds[1,z]),'inference':'paired fixed-image exploratory interval; no equivalence claim'})
        status(f'커널 짝 비교: 시드 {seed}, {role} 완료')
    adj=holm([r['McNemar_exact_p'] for r in kerneltests])
    for r,p in zip(kerneltests,adj):r['McNemar_Holm_p']=p
    for name,rs in [('prediction_changes',changes),('kernel_output_comparison',summaries),('changed_photo_margin_distribution',distribution),('kernel_changes_by_shared_margin_bin',margins),('kernel_prediction_McNemar',kerneltests),('paired_condition_kernel_differences',paired),('intermediate_kernel_differences',statictensors)]:csvout(ROOT/'results'/f'{name}.csv',rs)
# Full numerical comparison tables: preserve the supplied semantic keys and distinguish continuous changes from decisions.
specs={
 'own_errors':(['seed','role','split','site'],['MSE','SQNR_dB','outside_elements']),
 'common_reference_cross':(['seed','INT8','reference','site'],['MSE','SQNR_dB']),
 'local_quantization':(['seed','role','split','condition'],['MSE','SQNR_dB','delta_CE','accuracy_percent','flip_count','round_MSE','clip_increment_MSE','round_clip_cross']),
 'local_clipping_direct_effect':(['seed','role','split'],['clip_increment_to_observed_MSE','clip_vs_round_only_flip_count','clip_vs_round_only_delta_CE']),
 'mean_residual_components':(['seed','role','site','split'],['MSE','own_sample_mean_fraction','residual_MSE_using_calibration_mean','cross_term']),
 'downstream_quantization':(['seed','role','site'],['actual_logit_error_MSE','propagated_error_MSE','tail_error_MSE','cross_term']),
 'main_conditions_189':(['seed','role','condition'],['delta_CE','accuracy','flip','feature_MSE','SQNR_dB','T1','T2','T1_error','T12_error']),
 'random_direction_conditions_162':(['seed','role','direction_index','k'],['delta_CE','accuracy','flip','T1_error','T12_error']),
 'confirmatory_CE_tests':(['seed','role'],['mean_delta_CE','sign_flip_p','sign_flip_Holm_p','accuracy_change_pp','McNemar_exact_p','McNemar_Holm_p']),
 'auxiliary_common_zero_40':(['kind','seed','role','site','k'],['delta_CE','flip_count','feature_MSE_vs_same_grid_baseline','feature_changed_elements']),
 'QAT_reference_decomposition':(['seed','split','site'],['INT8_minus_shadow_MSE','INT8_minus_fake_MSE','fake_minus_shadow_MSE','cross_term','INT8_vs_fake_SQNR_dB','INT8_fake_to_INT8_shadow_MSE_ratio']),
 'curvature_rank_comparison':(['seed','role','group'],['rho_T2_vs_second_remainder','rho_error_signal_ratio_vs_second_remainder','rho_difference','rho_difference_CI_low','rho_difference_CI_high']),
 'spatial_error_analysis':(['seed','role'],['MSE_ratio_PW_to_pre_requant_mean','covariance_to_variance_ratio','GAP_minus_mean_PW_error_MSE']),
 'loss_direction_per_error_energy':(['seed','role'],['mean_T1_per_MSE','mean_delta_CE_per_MSE','mean_abs_T1_per_MSE','common_logit_MSE_fraction']),
 'calibration128_sensitivity':(['seed','role','site'],[]),
 'CE_component_interactions':(['seed','role','site'],[]),
 'logit_common_relative':(['seed','role','split'],[]),
 'FP32_function_changes':(['seed','site','reference','other'],[]),
 'mean_loss_gradients':(['seed','role','reference','split'],[]),
 'QAT_fake_classification':(['seed','split'],[]),
 'QAT_fake_loss_gradients':(['seed','split'],[]),
 'curvature_incremental_MAE':(['seed','role','group','condition'],[]),
 'clipped_rank_margin':(['seed','role','split','side','margin_bin'],[]),
 'local_clipped_element_ranks':(['seed','role','split','side','margin_bin'],[]),
 'condition_margin_bins':(['seed','role','condition','boundary_source','bin'],[]),
 'SQNR_difference_CI':(['seed','site','comparison'],[]),
 'local_condition_CI':(['seed','role','condition'],[]),
 'weight_rounding_positions':(['seed','variable','comparison'],[])}
full=[];verdicts=[]
for name,(keys,fields) in specs.items():
    old=list(csv.DictReader((PRIOR/'results'/f'{name}.csv').open()));new=list(csv.DictReader((ROOT/'results'/f'{name}.csv').open()));lookup={tuple(r.get(k,'') for k in keys):r for r in old};assert len(lookup)==len(old)
    for r in new:
      key=tuple(r.get(k,'') for k in keys);o=lookup[key]
      # Compare every numeric result column, including conditional intervals; identity keys are not outcomes.
      for f in [k for k in r if k not in keys]:
        if r.get(f,'')=='' or o.get(f,'')=='':continue
        try:a=float(o[f]);b=float(r[f])
        except (TypeError,ValueError):continue
        rule='단일 연속값에는 사전 결론 문턱 없음';changed='해당 없음'
        if f in ['sign_flip_Holm_p','McNemar_Holm_p']:
            rule='Holm p < 0.05';changed=str((a<.05)!=(b<.05))
        elif f=='own_sample_mean_fraction':rule='평균 성분 < 1/2이면 기술적 잔차 우세';changed=str((a<.5)!=(b<.5))
        elif f in ['mean_delta_CE','delta_CE']:rule='평균 CE 변화 부호; 유의성 판정과 별개';changed=str(np.sign(a)!=np.sign(b))
        elif f=='clip_vs_round_only_flip_count':rule='국소 클리핑 추가 예측 전환 0 여부';changed=str((a==0)!=(b==0))
        elif f=='rho_difference_CI_low':rule='상관 차이 조건부 구간 하한 > 0 여부';changed=str((a>0)!=(b>0))
        full.append({'table':name,**{k:r.get(k,'') for k in keys},'metric':f,'builtin':a,'XNNPACK':b,'difference':b-a,'decision_rule':rule,'conclusion_changed':changed})
csvout(ROOT/'results/all_metric_kernel_comparison.csv',full)
before=read(PRIOR/'results/stage1.json');after=read(ROOT/'results/stage1.json')
put(ROOT/'results/comparison_complete.json',{'time':now(),'paired_condition_rows':len(paired),'full_comparison_rows':len(full),'changed_photo_rows':len(changes),'unique_changed_validation_photos':len(set(r['CIFAR_training_file_index'] for r in changes if r['split']=='validation' and r['role'] in REF)),'builtin_SQNR_premise':before['all_three_premise'],'XNNPACK_SQNR_premise':after['all_three_premise'],'measured_sites':SITES,'unavailable_requested_sites':[],'unobservable_scope':'Original uninstrumented XNNPACK fused PW/GAP internals cannot be read; preserved delegated measurements are available and final outputs/direct INT8 logits exactly agree.','test_used':False})
status('STAGE3_DONE: 커널별 전체 수치 비교·변경 사진 목록·마진 분포·짝 구간 계산 완료.')
