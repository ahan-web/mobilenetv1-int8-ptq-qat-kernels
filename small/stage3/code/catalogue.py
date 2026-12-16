"""Collect saved validation predictions; never execute a model."""
import csv
from pathlib import Path
import numpy as np
from common import ROOT, STAGE, read, write, sha

def model_set(epoch, catalogue):
    result=[]
    for seed in [0,1,2]:
        for row in catalogue:
            if row['training_seed']!=seed:continue
            if row['role'] in ['A','B']:
                wanted=row['file'].startswith(f'stage1/t{seed}/deployment/')
            else:
                prefix=f'stage1/t{seed}/deployment/' if epoch==10 else f'stage3/sensitivity/e{epoch}/t{seed}/deployment/'
                wanted=row['file'].startswith(prefix)
            if wanted:result.append(row)
    assert len(result)==36,(epoch,len(result))
    return result

def collect():
    by_file={}
    for seed in [0,1,2]:
        for row in read(ROOT/f'stage1/t{seed}/deployment/report.json')['rows']:
            ep=0 if row['role'] in ['A','B'] else 10
            by_file[row['file']]={**row,'additional_epochs':ep,'condition':'random_n512_channel' if row['format']=='INT8' else None,'predictions_file':str(Path(row['file']).with_suffix('.predictions.npz')),'reused':True}
        for ep in [5,20]:
            for row in read(STAGE/f'sensitivity/e{ep}/t{seed}/deployment/report.json')['rows']:by_file[row['file']]=row
        for row in read(STAGE/f'calibration/t{seed}/report.json')['rows']:
            by_file.setdefault(row['file'],row)
    rows=list(by_file.values());assert len(rows)==174
    assert sum(r['format']=='INT8' for r in rows)==153
    common_ids=common_labels=None
    for row in rows:
        assert sha(ROOT/row['file'])==row['sha256']
        z=np.load(ROOT/row['predictions_file'],allow_pickle=False)
        if common_ids is None:common_ids=z['image_ids'];common_labels=z['labels']
        assert np.array_equal(z['image_ids'],common_ids) and np.array_equal(z['labels'],common_labels)
        assert len(common_ids)==5000 and int(np.sum(z['predictions']==z['labels']))==row['correct']
        row['accuracy_percent']=100*row['correct']/5000
        reference={'B':'A','D':'C','E':'E_shadow'}.get(row['role'])
        row['own_FP32_reference']=reference
        if reference:
            candidates=model_set(row['additional_epochs'] if row['role']!='B' else 10,list(by_file.values()))
            ref=next(x for x in candidates if x['role']==reference and x['training_seed']==row['training_seed'])
            row['own_FP32_loss_pp']=100*(ref['correct']-row['correct'])/5000
        else:row['own_FP32_loss_pp']=None
    write(STAGE/'results/catalogue.json',rows)
    fields=['role','training_seed','sampling_seed','additional_epochs','condition','format','correct','samples','accuracy_percent','own_FP32_reference','own_FP32_loss_pp','file_bytes','reused','file','sha256','predictions_file']
    with (STAGE/'results/validation_accuracy.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows({k:r.get(k) for k in fields} for r in rows)
    sensitivity=[]
    for ep in [5,10,20]:
        models=model_set(ep,rows)
        for seed in [0,1,2]:
            chosen=[r for r in models if r['training_seed']==seed]
            means={role:float(np.mean([r['accuracy_percent'] for r in chosen if r['role']==role])) for role in ['A','B','C','D','E_shadow','E']}
            sensitivity.append({'epochs':ep,'training_seed':seed,**{f'{k}_accuracy_percent':v for k,v in means.items()},'E_minus_D_pp':means['E']-means['D'],'E_own_FP32_loss_pp':means['E_shadow']-means['E'],'D_own_FP32_loss_pp':means['C']-means['D'],'C_minus_A_pp':means['C']-means['A']})
    with (STAGE/'results/epoch_sensitivity.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(sensitivity[0]));w.writeheader();w.writerows(sensitivity)
    summaries=[]
    for role in ['B','D']:
        for condition in read(STAGE/'spec/validation_protocol.json')['calibration_conditions']:
            selected=[]
            for seed in [0,1,2]:
                report=read(STAGE/f'calibration/t{seed}/report.json')['rows']
                selected.extend(by_file[r['file']] for r in report if r['role']==role and r['condition']==condition['id'])
            assert len(selected)==9
            summaries.append({'role':role,'condition':condition['id'],'mean_accuracy_percent':float(np.mean([r['accuracy_percent'] for r in selected])),'mean_own_FP32_loss_pp':float(np.mean([r['own_FP32_loss_pp'] for r in selected])),'worst_own_FP32_loss_pp':max(r['own_FP32_loss_pp'] for r in selected),'mean_conversion_seconds':float(np.mean([r['conversion_seconds'] for r in selected])),'models':9,'reused':sum(r['reused'] for r in selected)})
    with (STAGE/'results/calibration_summary.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(summaries[0]));w.writeheader();w.writerows(summaries)
    print('CATALOGUE_COMPLETE',len(rows))

if __name__=='__main__':collect()
