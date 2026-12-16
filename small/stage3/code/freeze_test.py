"""Choose only from validation, then freeze exact files before opening official test."""
import json, shutil, time
from common import ROOT, STAGE, PROTOCOL, read, write, sha, guard
from catalogue import model_set

def main():
    guard(sha(PROTOCOL));assert not (STAGE/'official_test').exists()
    required=['results/catalogue.json','results/statistics_validation/summary.json']
    catalogue=read(STAGE/'results/catalogue.json');candidates=[]
    for epoch in [5,10,20]:
        models=model_set(epoch,catalogue);e=[r for r in models if r['role']=='E'];assert len(e)==9
        candidates.append({'epochs':epoch,'E_total_correct_over9':sum(r['correct'] for r in e),'E_mean_accuracy_percent':100*sum(r['correct'] for r in e)/(9*5000)})
    selected=sorted(candidates,key=lambda r:(-r['E_total_correct_over9'],r['epochs']))[0]['epochs']
    models=model_set(selected,catalogue)
    for row in models:assert sha(ROOT/row['file'])==row['sha256']
    code={str(p.relative_to(ROOT)):sha(p) for p in (STAGE/'code').glob('*') if p.is_file() and p.suffix in ['.py','.sh','.cc']}
    freeze={'status':'CHOICES_FROZEN_BEFORE_TEST','selected_epochs':selected,'selected_by':'highest mean E validation accuracy, exact count tie -> shorter epoch','epoch_candidates':candidates,'calibration':'default_minmax_perchannel_random_N512','C_D_matched_to_selected_QAT_epochs':True,'calibration_sensitivity_not_used_for_selection':True,'models':models,'logical_models':len(models),'unique_file_hashes':len({r['sha256'] for r in models}),'identical_file_hash_policy':'evaluate once and reuse the same predictions for aliases','validation_protocol_sha256':sha(PROTOCOL),'code_sha256':code,'completed_validation_evidence_sha256':{p:sha(STAGE/p) for p in required},'official_test_images':10000,'official_test_file':'inputs/test_batch','official_test_read_before_freeze':False,'freeze_unix':time.time(),'no_test_driven_changes':True}
    path=STAGE/'spec/official_model_freeze.json';assert not path.exists();write(path,freeze)
    write(STAGE/'spec/official_test_gate.json',{'protocol_sha256':sha(PROTOCOL),'root_spec_sha256':sha(ROOT/'spec/final_frozen.yaml'),'model_freeze_sha256':sha(path)})
    print('OFFICIAL_MODELS_FROZEN',selected,len(models),freeze['unique_file_hashes'])

if __name__=='__main__':main()
