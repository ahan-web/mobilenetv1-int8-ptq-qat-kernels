from analysis_common import M,R,read,put,sha,guard,model_set
import csv,time
import numpy as np
assert not (M/'spec/selected_model_freeze.json').exists(),'Selection is already frozen; verify existing evidence instead of regenerating it.'
rows=[]
for p in sorted((M/'deployments').glob('*/report.json')):rows.extend(read(p)['rows'])
assert len(rows)==84 and sum(r['format']=='INT8' for r in rows)==63
ids=np.load(R/'inputs/validation.npy');labels=None
for row in rows:
 guard();assert sha(M/row['file'])==row['sha256'];z=np.load(M/row['predictions_file'],allow_pickle=False);assert np.array_equal(z['ids'],ids) and len(ids)==5000
 if labels is None:labels=z['labels']
 assert np.array_equal(z['labels'],labels) and int(np.sum(z['predictions']==labels))==row['correct']
 row['accuracy_percent']=row['correct']/50;reference={'B':'A','D':'C','E':'E_shadow'}.get(row['role']);row['own_FP32_reference']=reference;row['own_FP32_loss_pp']=None
 if reference:
  ref=next(r for r in rows if r['role']==reference and r['training_seed']==row['training_seed'] and r['additional_epochs']==row['additional_epochs']);row['own_FP32_loss_pp']=(ref['correct']-row['correct'])/50
put(M/'results/catalogue.json',rows)
with (M/'results/validation_accuracy.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
lengths=[];seedrows=[]
for epochs in [5,10,20]:
 models=model_set(epochs,rows);e=[r for r in models if r['role']=='E'];assert len(e)==9;total=sum(r['correct'] for r in e);lengths.append({'epochs':epochs,'sum_E_correct':total,'models':9,'images_per_model':5000,'mean_E_accuracy_percent':total/(9*50)})
 for seed in [0,1,2]:
  by={role:[r for r in models if r['role']==role and r['training_seed']==seed] for role in ['A','B','C','D','E_shadow','E']};means={k:sum(r['correct'] for r in v)/(len(v)*50) for k,v in by.items()};seedrows.append({'epochs':epochs,'seed':seed,**means,'E_minus_D_pp':means['E']-means['D'],'C_minus_A_pp':means['C']-means['A'],'B_loss_pp':means['A']-means['B'],'D_loss_pp':means['C']-means['D'],'E_loss_pp':means['E_shadow']-means['E'],'native_C_accuracy_percent':read(M/'runs'/f'e{epochs}'/f's{seed}'/'ordinary/complete.json')['final_correct']/50,'native_QAT_simulation_accuracy_percent':read(M/'runs'/f'e{epochs}'/f's{seed}'/'qat/complete.json')['final_correct']/50,'E_deployed_minus_native_simulation_pp':means['E']-read(M/'runs'/f'e{epochs}'/f's{seed}'/'qat/complete.json')['final_correct']/50})
chosen=sorted(lengths,key=lambda r:(-r['sum_E_correct'],r['epochs']))[0]['epochs'];selection={'selected_epochs':chosen,'rule':'highest9model sum E validation correct; ties shortest; same C/D length','evidence':lengths,'test_used':False,'selection_at_unix':time.time(),'selection_bias':'same validation images used for recipe/checkpoint/length; no independent-test claim'};put(M/'results/selection.json',selection)
for name,data in [('epoch_selection',lengths),('seed_summary',seedrows)]:
 with (M/'results'/f'{name}.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
selected=model_set(chosen,rows);put(M/'results/selected_models.json',selected)
manifest={'selected_epochs':chosen,'selection_rule_sha256':sha(M/'spec/frozen.json'),'selection_evidence_sha256':sha(M/'results/selection.json'),'models':[{k:r[k] for k in ['role','training_seed','sampling_seed','additional_epochs','file','sha256','format']} for r in selected],'test_used':False,'status':'FROZEN'};put(M/'spec/selected_model_freeze.json',manifest)
put(M/'spec/selected_model_freeze_hash.json',{'sha256':sha(M/'spec/selected_model_freeze.json')})
print('CATALOGUE_AND_SELECTION_COMPLETE',chosen)
