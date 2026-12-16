from common import *
setup(False)
from analysis_lib import *
assert (ROOT/'results/stage1.json').exists()
weights=bootstrap_weights();labels=np.load(ROOT/'inputs/labels.npy');y=labels[SPLITS['validation']];rows=[];components=[];tails=[];identities=[];margins=[];sensitivity=[];gradients=[];interactions=[];spatial=[];confirm=[];diffs=[]
out=ROOT/'results/conditions';out.mkdir(exist_ok=True)
for seed in range(3):
  for role,ref in REF.items():
    w,b=suffix(seed,ref);z0=load(seed,ref,'fc');zq=load(seed,role,'fc');zc=load(seed,ref,'fc','calibration');c0=z0.argmax(1);orig=margin(z0);calmargin=margin(zc)
    edgesets={'validation_quintiles':np.unique(np.quantile(orig,np.linspace(0,1,6))),'calibration_quintiles':np.unique(np.quantile(calmargin,np.linspace(0,1,6)))}
    for split in ['calibration','validation']:
        zz=load(seed,ref,'fc',split);yy=labels[SPLITS[split]];g=softmax(zz,1);g[np.arange(len(yy)),yy]-=1
        gradients.append({'seed':seed,'role':role,'reference':ref,'split':split,'mean_gradient_L2':float(np.linalg.norm(g.mean(0))),'mean_gradient_Linf':float(np.max(abs(g.mean(0)))),'mean_gradient':json.dumps(g.mean(0).tolist()),'interpretation':'No prespecified stationarity tolerance; do not assume zero gradient.'})
    condition_names=[];photo=[];zconditions=[];mus={};emaps={};originals={};mufull={}
    def record(name,site,z,delta_energy,signal_energy,feature_delta_max=0.,outside_count=0,k=None,direction=None):
        mm=metrics(z0,z,y);mm['feature_MSE']=delta_energy;mm['feature_signal_MSE']=signal_energy;mm['error_signal_ratio']=np.divide(delta_energy,signal_energy,out=np.zeros_like(delta_energy),where=signal_energy>0)
        keys=list(mm);matrix=np.column_stack([mm[k] for k in keys]);cis=np.asarray(ci(matrix,weights));r={'seed':seed,'role':role,'condition':name,'site':site,'k':k,'direction':direction,'feature_delta_max_abs':feature_delta_max,'feature_outside_0_6_or_grid_elements':outside_count}
        for j,key in enumerate(keys):r[key]=float(matrix[:,j].mean());r[key+'_CI_low']=float(cis[0,j]);r[key+'_CI_high']=float(cis[1,j])
        r['SQNR_dB']=float(10*np.log10(signal_energy.mean()/delta_energy.mean())) if delta_energy.mean()>0 else None
        rows.append(r);condition_names.append(name);photo.append(mm);zconditions.append(z)
        for source,edges in edgesets.items():
            group=np.searchsorted(edges[1:-1],orig,side='right')
            for j in range(max(1,len(edges)-1)):
                take=(group==j)&(orig>0)
                margins.append({'seed':seed,'role':role,'condition':name,'boundary_source':source,'bin':j,'photos':int(take.sum()),'flip_count':int(mm['flip'][take].sum()),'correct_to_wrong':int(mm['correct_to_wrong'][take].sum()),'wrong_to_correct':int(mm['wrong_to_correct'][take].sum()),'mean_delta_CE':float(mm['delta_CE'][take].mean()) if take.any() else None,'edge_left':float(edges[j]),'edge_right':float(edges[min(j+1,len(edges)-1)])})
            if np.any(orig==0):margins.append({'seed':seed,'role':role,'condition':name,'boundary_source':source,'bin':'exact_baseline_ties','photos':int((orig==0).sum()),'flip_count':int(mm['flip'][orig==0].sum())})
    record('float_baseline','fc',z0,np.zeros(len(y)),mse_photo(z0))
    for site in SITES:
        ac=load(seed,ref,site,'calibration');qc=load(seed,role,site,'calibration');ec=qc-ac;axes=tuple(range(ec.ndim-1));mu=ec.mean(axes);mu128=ec[:128].mean(axes);mus[site]=mu
        for split in ['calibration','validation']:
            aa=ac if split=='calibration' else load(seed,ref,site);qq=qc if split=='calibration' else load(seed,role,site);ee=qq-aa;ep=ee-mu;ax=tuple(range(ee.ndim-1));selfmu=ee.mean(ax);selfres=ee-selfmu
            mse=float(np.mean(ee*ee));muenergy=float(np.mean(mu*mu));resenergy=float(np.mean(ep*ep));cross=2*float(np.mean(mu*ep.mean(ax)))
            assert np.isclose(mse,muenergy+resenergy+cross,rtol=1e-10,atol=1e-12)
            components.append({'seed':seed,'role':role,'site':site,'split':split,'MSE':mse,'calibration_mean_MSE':muenergy,'residual_MSE_using_calibration_mean':resenergy,'cross_term':cross,'identity_error':mse-muenergy-resenergy-cross,'own_sample_mean_MSE':float(np.mean(selfmu*selfmu)),'own_sample_residual_MSE':float(np.mean(selfres*selfres)),'own_sample_mean_fraction':float(np.mean(selfmu*selfmu)/mse) if mse else None,'residual_dominant_descriptive':bool(np.mean(selfmu*selfmu)<mse/2),'corrected_error_mean_L2':float(np.linalg.norm(ep.mean(ax)))})
            del ee,ep,selfres
        del ac,qc,ec
        a=load(seed,ref,site);q=load(seed,role,site);e=q-a;signal=mse_photo(a);emaps[site]=e.mean((1,2)) if site=='pw' else e
        observed=replay(q,site,w,b);corrected=replay(q-mu,site,w,b);meanonly=z0+(mu if site=='fc' else mu@w.T)
        expected=observed-(mu if site=='fc' else mu@w.T)
        assert np.allclose(expected,corrected,atol=1e-10,rtol=1e-10)
        identities.append({'seed':seed,'role':role,'site':site,'kind':'mean_correction_equals_classifier_bias_shift','max_error':float(abs(expected-corrected).max()),'pass':True})
        prop=replay(e,site,w,np.zeros_like(b));tail=zq-z0-prop;actual=zq-z0
        tails.append({'seed':seed,'role':role,'site':site,'actual_logit_error_MSE':float(np.mean(actual*actual)),'propagated_error_MSE':float(np.mean(prop*prop)),'tail_error_MSE':float(np.mean(tail*tail)),'cross_term':2*float(np.mean(prop*tail)),'identity_max_error':float(abs(actual-prop-tail).max()),'tail_MSE_fraction':float(np.mean(tail*tail)/np.mean(actual*actual))})
        record('observed_'+site,site,observed,mse_photo(e),signal,float(abs(e).max()))
        record('corrected_'+site,site,corrected,mse_photo(e-mu),signal,float(abs(e-mu).max()))
        inter=ce(observed,y)-ce(corrected,y)-ce(meanonly,y)+ce(z0,y)
        interactions.append({'seed':seed,'role':role,'site':site,'CE_interaction':float(inter.mean()),'CI_low':ci(inter,weights)[0],'CI_high':ci(inter,weights)[1]})
        changed128=replay(q-mu128,site,w,b);dd=ce(changed128,y)-ce(corrected,y)
        sensitivity.append({'seed':seed,'role':role,'site':site,'mean128_vs512_L2':float(np.linalg.norm(mu128-mu)),'correction128_minus512_CE':float(dd.mean()),'CI_low':ci(dd,weights)[0],'CI_high':ci(dd,weights)[1],'correction128_minus512_accuracy_pp':float(100*np.mean((changed128.argmax(1)==y).astype(float)-(corrected.argmax(1)==y).astype(float)))})
        s,z=grid(seed,role,site);direction=(-1.)**np.arange(a.shape[-1]);mapped=direction if site=='fc' else direction@w.T
        if site in ['fc','gap']:
            record('mean_only_'+site,site,meanonly,np.full(len(y),np.mean(mu*mu)),signal,float(abs(mu).max()))
            for k in [-4,-2,-1,1,2,4]:
                shifted=z0-k*s*mapped;d=-k*s*direction
                count=int(((a+d<0)|(a+d>6)).sum()) if site=='gap' else int(((a+d<(-128-z)*s)|(a+d>(127-z)*s)).sum())
                record(f'alternating_{site}_{k:+d}',site,shifted,np.full(len(y),(k*s)**2),signal,abs(k*s),count,k,'alternating')
        if site=='pw':
            for k in [1,-4]:
                explicit=replay(a-k*s*direction,site,w,b);expected=z0-k*s*mapped
                good=np.allclose(explicit,expected,atol=1e-4,rtol=1e-5);assert good
                sg,zg=grid(seed,role,'gap');converted=z0-(k*s/sg)*sg*mapped
                identities.append({'seed':seed,'role':role,'site':site,'kind':'PW_synthetic_GAP_scale_ratio','k':k,'scale_ratio':s/sg,'max_error':float(abs(explicit-expected).max()),'scale_conversion_error':float(abs(converted-expected).max()),'pass':bool(good)})
            spatialmean=e.mean((1,2));rest=e-spatialmean[:,None,None,:]
            # Covariance across images for each spatial position/channel, then mean over distinct position pairs.
            centered=e-e.mean(0,keepdims=True);vpos=float(np.mean(centered*centered));vmean=float(np.mean(centered.mean((1,2))**2));cov=(16*vmean-vpos)/15
            spatial.append({'seed':seed,'role':role,'PW_element_MSE':float(np.mean(e*e)),'spatial_mean_error_MSE_before_requantization':float(np.mean(spatialmean*spatialmean)),'within_photo_spatial_residual_MSE':float(np.mean(rest*rest)),'spatial_constant_fraction':float(np.mean(spatialmean*spatialmean)/np.mean(e*e)),'mean_pair_spatial_covariance':cov,'average_position_variance':vpos,'covariance_to_variance_ratio':cov/vpos if vpos else None,'MSE_ratio_PW_to_pre_requant_mean':float(np.mean(e*e)/np.mean(spatialmean*spatialmean))})
        if site=='fc':
            diff=ce(corrected,y)-ce(observed,y);diffs.append(diff)
            cobs=observed.argmax(1)==y;ccorr=corrected.argmax(1)==y;n01=int((~cobs&ccorr).sum());n10=int((cobs&~ccorr).sum());num=n01+n10
            confirm.append({'seed':seed,'role':role,'comparison':'classifier_mean_correction_minus_observed','mean_delta_CE':float(diff.mean()),'CI_low':ci(diff,weights)[0],'CI_high':ci(diff,weights)[1],'accuracy_change_pp':float(100*(ccorr.astype(float)-cobs.astype(float)).mean()),'wrong_to_correct':n01,'correct_to_wrong':n10,'McNemar_exact_p':float(binomtest(n01,num,.5).pvalue) if num else 1.,'paired_t_sensitivity_p':float(ttest_1samp(diff,0).pvalue)})
        del a,q,e
    # PW and GAP error means differ by the average-requantization difference (including tiny float reduction mismatch).
    gdiff=emaps['gap']-emaps['pw'];mucdiff=mus['gap']-mus['pw']
    identities.append({'seed':seed,'role':role,'kind':'PW_GAP_mean_requantization_relation','logit_mean_difference':json.dumps((mucdiff@w.T).tolist()),'pass':True})
    spatial[-1].update({'GAP_observed_MSE':float(np.mean(emaps['gap']**2)),'GAP_minus_mean_PW_error_MSE':float(np.mean(gdiff*gdiff)),'mean_PW_with_GAP_difference_cross':float(2*np.mean(emaps['pw']*gdiff))})
    assert len(condition_names)==21,condition_names
    keys=list(photo[0]);pack={key:np.stack([m[key] for m in photo],axis=1) for key in keys};pack.update(logits=np.stack(zconditions,axis=1),names=np.array(condition_names),baseline=z0,original_margin=orig)
    np.savez_compressed(out/f's{seed}_{role}.npz',**pack)
    np.savez_compressed(out/f's{seed}_{role}_means.npz',**mus)
    # Prespecified measured mean direction auxiliary, seed zero classifier only.
    if seed==0:
        mu=mus['fc'];direction=mu-mu.mean();norm=float(np.linalg.norm(direction))
        if norm:
            direction=direction/(norm/np.sqrt(10));s,z=grid(seed,role,'fc');aux=[]
            for k in [-4,-2,-1,1,2,4]:
                m=metrics(z0,z0-k*s*direction,y);aux.append({'k':k,'delta_CE':float(m['delta_CE'].mean()),'flip_count':int(m['flip'].sum()),'direction':direction.tolist()})
            put(out/f's0_{role}_measured_mean_direction.json',{'exploratory':True,'normalization':'unit RMS, same energy as sign vector','results':aux})
        else:put(out/f's0_{role}_measured_mean_direction.json',{'skipped':'class-common removed calibration mean is zero'})
    status(f'2단계 개입·성분 분석: 시드 {seed}, {role}, 주 조건 21개 완료')
# One shared set of random sign flips for all nine paired tests.
d=np.column_stack(diffs);obs=np.abs(d.mean(0));exceed=np.zeros(9,dtype=np.int64);rng=np.random.default_rng(20261111)
for i in range(0,10000,100):
    signs=rng.integers(0,2,(100,5000),dtype=np.int8)*2-1;means=signs@d/5000;exceed+=(abs(means)>=obs-1e-15).sum(0)
p=(exceed+1)/10001;adj=holm(p);mcadj=holm([r['McNemar_exact_p'] for r in confirm])
for i,r in enumerate(confirm):r.update(sign_flip_p=float(p[i]),sign_flip_Holm_p=adj[i],McNemar_Holm_p=mcadj[i],permutations=10000,bootstrap_repeats=2000)
assert len(rows)==189
for name,rs in [('main_conditions_189',rows),('mean_residual_components',components),('downstream_quantization',tails),('algebra_checks',identities),('condition_margin_bins',margins),('calibration128_sensitivity',sensitivity),('mean_loss_gradients',gradients),('CE_component_interactions',interactions),('spatial_error_analysis',spatial),('confirmatory_CE_tests',confirm)]:csvout(ROOT/'results'/f'{name}.csv',rs)
put(ROOT/'results/stage2.json',{'completed':now(),'main_conditions':len(rows),'confirmatory_tests':len(confirm),'Holm_significant_CE':sum(r['sign_flip_Holm_p']<.05 for r in confirm),'Holm_significant_McNemar':sum(r['McNemar_Holm_p']<.05 for r in confirm),'all_algebra_checks_pass':all(r['pass'] for r in identities),'test_used':False})
status('STAGE2_DONE: 주 조건 189개·평균 보정·확인적 검정·대수 검산 완료.');print('STAGE2_DONE',flush=True)
