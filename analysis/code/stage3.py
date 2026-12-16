from common import *
setup(False)
from analysis_lib import *
assert (ROOT/'results/stage2.json').exists()
for seed in range(3):assert (directory(seed,'QAT_fake')/'COMPLETE.json').exists()
weights=bootstrap_weights();labels=np.load(ROOT/'inputs/labels.npy');y=labels[SPLITS['validation']];random_rows=[];pairshifts=[];aux=[];curv=[];corr=[];qatro=[];qatgrad=[];qatsummary=[];weightrows=[];wv=[]
directions=read(ROOT/'inputs/frozen.json')['random_directions'];folder=ROOT/'results/conditions'
for seed in range(3):
  for role,ref in REF.items():
    z0=load(seed,ref,'fc');s,z=grid(seed,role,'fc');w,b=suffix(seed,ref)
    sg,zg=grid(seed,role,'gap');mapped=(-1.)**np.arange(512)@w.T
    wv.append({'seed':seed,'role':role,'GAP_direction_Wv':mapped.tolist(),'GAP_scale':sg,'pairwise_relative_change_per_k1':(-sg*(mapped[:,None]-mapped[None,:])).tolist()})
    photos=[];names=[]
    for d,v in enumerate(directions):
      v=np.asarray(v,dtype=float)
      for k in [-4,-2,-1,1,2,4]:
        u=-k*s*v;zz=z0+u;mm=metrics(z0,zz,y);mm['feature_MSE']=np.full(len(y),(k*s)**2);mm['feature_signal_MSE']=mse_photo(z0);mm['error_signal_ratio']=mm['feature_MSE']/mm['feature_signal_MSE']
        keys=list(mm);mat=np.column_stack([mm[a] for a in keys]);bounds=np.asarray(ci(mat,weights));r={'seed':seed,'role':role,'direction_index':d,'direction':json.dumps(v.tolist()),'k':k,'feature_MSE':(k*s)**2}
        for i,key in enumerate(keys):r[key]=float(mat[:,i].mean());r[key+'_CI_low']=float(bounds[0,i]);r[key+'_CI_high']=float(bounds[1,i])
        random_rows.append(r);photos.append(mm);names.append(f'random{d}_{k:+d}')
        for i in range(10):
          for j in range(i+1,10):pairshifts.append({'seed':seed,'role':role,'direction_index':d,'k':k,'class_i':i,'class_j':j,'change_z_i_minus_z_j':float(u[i]-u[j])})
    np.savez_compressed(folder/f's{seed}_{role}_random.npz',names=np.array(names),**{key:np.stack([m[key] for m in photos],axis=1) for key in photos[0]})
    for k in [-4,4]:
        mm=metrics(z0,z0-k*s,y);assert int(mm['flip'].sum())==0 and abs(mm['delta_CE']).max()<1e-12
        aux.append({'kind':'common_logit_shift','seed':seed,'role':role,'site':'fc','k':k,'delta_CE':float(mm['delta_CE'].mean()),'max_abs_delta_CE':float(abs(mm['delta_CE']).max()),'flip_count':int(mm['flip'].sum()),'pass':True})
    for group,file in [('main',folder/f's{seed}_{role}.npz'),('random',folder/f's{seed}_{role}_random.npz')]:
        pack=np.load(file);names=pack['names'];use=np.array([i for i,n in enumerate(names) if n!='float_baseline'])
        for i in use:
            delta=pack['T1_error'][:,i]-pack['T12_error'][:,i];bounds=ci(delta,weights)
            curv.append({'seed':seed,'role':role,'group':group,'condition':str(names[i]),'T1_MAE':float(pack['T1_error'][:,i].mean()),'T12_MAE':float(pack['T12_error'][:,i].mean()),'T1_minus_T12_MAE':float(delta.mean()),'CI_low':bounds[0],'CI_high':bounds[1]})
        # Compare ranks of condition means; resample photos jointly across every condition.
        t2=pack['T2'][:,use];num=pack['feature_MSE'][:,use];den=pack['feature_signal_MSE'][:,use];rem=pack['second_remainder'][:,use]
        def rho(a,b):
            if np.ptp(a)==0 or np.ptp(b)==0:return None
            return float(spearmanr(a,b).statistic)
        rt=rho(t2.mean(0),rem.mean(0));rr=rho(num.mean(0)/den.mean(0),rem.mean(0));bt=weights@t2;br=(weights@num)/(weights@den);by=weights@rem;diff=[]
        for i in range(2000):
            a=rho(bt[i],by[i]);b0=rho(br[i],by[i])
            if a is not None and b0 is not None:diff.append(a-b0)
        bounds=np.quantile(diff,[.025,.975]).tolist() if diff else [None,None]
        corr.append({'seed':seed,'role':role,'group':group,'conditions':len(use),'rho_T2_vs_second_remainder':rt,'rho_error_signal_ratio_vs_second_remainder':rr,'rho_difference':rt-rr if rt is not None and rr is not None else None,'rho_difference_CI_low':bounds[0],'rho_difference_CI_high':bounds[1],'valid_bootstraps':len(diff)})
  for split,sl in SPLITS.items():
    yy=labels[sl]
    for site in SITES:
        shadow=load(seed,'E_shadow',site,split);fake=load(seed,'QAT_fake',site,split);q=load(seed,'E',site,split);conv=q-fake;rem=fake-shadow;total=q-shadow
        identity_error=float(np.mean(total*total)-np.mean(conv*conv)-np.mean(rem*rem)-2*np.mean(conv*rem));assert abs(identity_error)<1e-10
        qatro.append({'seed':seed,'split':split,'site':site,'INT8_minus_shadow_MSE':float(np.mean(total*total)),'INT8_minus_fake_MSE':float(np.mean(conv*conv)),'fake_minus_shadow_MSE':float(np.mean(rem*rem)),'cross_term':float(2*np.mean(conv*rem)),'INT8_vs_fake_SQNR_dB':energy(fake,q)['SQNR_dB'],'fake_vs_shadow_SQNR_dB':energy(shadow,fake)['SQNR_dB'],'identity_error':identity_error,'INT8_fake_to_INT8_shadow_MSE_ratio':float(np.mean(conv*conv)/np.mean(total*total))})
        if site=='fc':
            fprob=load(seed,'QAT_fake','prob',split);p=softmax(fake,1);g=p.copy();g[np.arange(len(yy)),yy]-=1
            qatgrad.append({'seed':seed,'split':split,'mean_gradient_L2':float(np.linalg.norm(g.mean(0))),'mean_gradient':json.dumps(g.mean(0).tolist()),'softmax_of_fake_logits_vs_fake_output_maxabs':float(abs(p-fprob).max())})
            row={'seed':seed,'split':split,'shadow_CE':float(ce(shadow,yy).mean()),'fake_CE':float(ce(fake,yy).mean()),'INT8_logit_CE':float(ce(q,yy).mean()),'shadow_accuracy_percent':float(100*np.mean(shadow.argmax(1)==yy)),'fake_accuracy_percent':float(100*np.mean(fake.argmax(1)==yy)),'INT8_logit_accuracy_percent':float(100*np.mean(q.argmax(1)==yy))}
            if split=='validation':
                for name,diff0 in [('INT8_minus_fake_CE',ce(q,yy)-ce(fake,yy)),('fake_minus_shadow_CE',ce(fake,yy)-ce(shadow,yy))]:
                    lo,hi=ci(diff0,weights);row[name]=float(diff0.mean());row[name+'_CI_low']=lo;row[name+'_CI_high']=hi
            qatsummary.append(row)
        del shadow,fake,q,conv,rem,total
    status(f'3단계 QAT 모사 비교: 시드 {seed}, {split} 완료')
  for r in read(directory(seed,'QAT_fake')/'weight_rounding.json')['rows']:
      weightrows.append({'seed':seed,**{k:json.dumps(v) if isinstance(v,list) else v for k,v in r.items()}})
# Zero-point auxiliary: only seed-zero QAT and the original 128 diagnostic images.
seed=0;role='E';ref='E_shadow';w,b=suffix(seed,ref);yy=labels[:128]
for site in SITES:
    a=load(seed,ref,site,'diagnostic');s,z=grid(seed,role,site);qb=quant(a,s,z);zb=replay(qb,site,w,b)
    for k in [0,-1,1,-2,2,-4,4]+([-7] if site=='pw' else []):
        newz=z+k
        if not -128<=newz<=127:aux.append({'kind':'zero_point','site':site,'k':k,'valid':False});continue
        qn=quant(a,s,newz);zn=replay(qn,site,w,b);mm=metrics(zb,zn,yy)
        aux.append({'kind':'zero_point','seed':0,'role':'E','site':site,'k':k,'valid':True,'zero_point':newz,'new_min':(-128-newz)*s,'new_max':(127-newz)*s,'feature_MSE_vs_same_grid_baseline':float(np.mean((qn-qb)**2)),'feature_changed_elements':int(np.count_nonzero(qn-qb)),'delta_CE':float(mm['delta_CE'].mean()),'flip_count':int(mm['flip'].sum()),'correct_to_wrong':int(mm['correct_to_wrong'].sum()),'wrong_to_correct':int(mm['wrong_to_correct'].sum()),'outside_reference_elements':int(((a<(-128-newz)*s)|(a>(127-newz)*s)).sum()),'lower_endpoint_elements':int((qn==(-128-newz)*s).sum()),'upper_endpoint_elements':int((qn==(127-newz)*s).sum())})
assert len(random_rows)==162 and len(aux)==40
for name,rs in [('random_direction_conditions_162',random_rows),('random_direction_class_pairs',pairshifts),('auxiliary_common_zero_40',aux),('curvature_incremental_MAE',curv),('curvature_rank_comparison',corr),('QAT_reference_decomposition',qatro),('QAT_fake_loss_gradients',qatgrad),('QAT_fake_classification',qatsummary),('weight_rounding_positions',weightrows)]:csvout(ROOT/'results'/f'{name}.csv',rs)
put(ROOT/'results/GAP_direction_shapes.json',wv)
put(ROOT/'results/stage3.json',{'completed':now(),'random_conditions':162,'common_shift_conditions':18,'zero_point_conditions':22,'local_conditions_from_stage1':21,'local_D_range_additional_exploratory':3,'QAT_fake_models':3,'all_common_shift_controls_pass':all(r.get('pass',True) for r in aux),'test_used':False})
status('3단계 완료: 무작위 부호·영점·곡률·가중치 위치·QAT 모사 기준 분석. 최종 대조와 결과요약 작성 대기.')
