"""One-shot official test, gated by a pre-test immutable model/spec/code manifest."""
import json, pickle, time
from pathlib import Path
from common import ROOT, STAGE, PROTOCOL, read, write, sha, guard, setup_environment
setup_environment()
import numpy as np
import tensorflow as tf
import csv

def main():
    gate=read(STAGE/'spec/official_test_gate.json');freeze_path=STAGE/'spec/official_model_freeze.json';freeze=read(freeze_path)
    def check():
        guard(gate['protocol_sha256'])
        assert sha(ROOT/'spec/final_frozen.yaml')==gate['root_spec_sha256']
        assert sha(freeze_path)==gate['model_freeze_sha256']
    check()
    assert all(sha(ROOT/path)==digest for path,digest in freeze['code_sha256'].items())
    assert all(sha(ROOT/r['file'])==r['sha256'] for r in freeze['models'])
    tf.config.threading.set_intra_op_parallelism_threads(8);tf.config.threading.set_inter_op_parallelism_threads(2)
    tf.config.experimental.enable_op_determinism();tf.config.experimental.enable_tensor_float_32_execution(False)
    assert not tf.config.list_physical_devices('GPU')
    dest=STAGE/'official_test';dest.mkdir(exist_ok=False);(dest/'predictions').mkdir()
    marker={'access_started_unix':time.time(),'model_freeze_sha256':gate['model_freeze_sha256'],'spec_sha256':gate['root_spec_sha256'],'one_shot_no_auto_retry':True}
    with (dest/'TEST_ACCESS_STARTED.json').open('x') as f:json.dump(marker,f,indent=2)
    # The official dataset is first opened only after every preceding check and marker.
    raw=(ROOT.parent/freeze['official_test_file']).read_bytes()
    import hashlib
    data_sha=hashlib.sha256(raw).hexdigest();data=pickle.loads(raw,encoding='bytes');del raw
    images=data[b'data'].reshape(-1,3,32,32).transpose(0,2,3,1).astype(np.float32)/127.5-1.
    labels=np.asarray(data[b'labels'],dtype=np.int64);image_ids=np.arange(len(labels),dtype=np.int64)
    assert images.shape==(10000,32,32,3) and len(labels)==10000 and set(labels)==set(range(10))
    write(dest/'data_receipt.json',{'file':freeze['official_test_file'],'sha256':data_sha,'images':10000,'opened_after_freeze':True,'opened_once_by_this_script':True,'freeze_unix':freeze['freeze_unix'],'access_unix':marker['access_started_unix']})
    evaluated={};rows=[]
    for row in freeze['models']:
        check();digest=row['sha256'];same_file_reuse=digest in evaluated
        if not same_file_reuse:
            path=ROOT/row['file'];assert sha(path)==digest;start=time.perf_counter();interpreter=tf.lite.Interpreter(model_path=str(path),num_threads=8);pred=[];last=None
            for first in range(0,10000,128):
                check();batch=images[first:first+128]
                if len(batch)!=last:
                    interpreter.resize_tensor_input(interpreter.get_input_details()[0]['index'],batch.shape,strict=True);interpreter.allocate_tensors();inp=interpreter.get_input_details()[0];output=interpreter.get_output_details()[0];last=len(batch)
                if inp['dtype']==np.int8:
                    scale,zero=inp['quantization'];assert scale>0;batch=np.clip(np.rint(batch/scale+zero),-128,127).astype(np.int8)
                interpreter.set_tensor(inp['index'],batch);interpreter.invoke();scores=interpreter.get_tensor(output['index']);assert np.isfinite(scores).all();pred.extend(scores.argmax(axis=1))
            predictions=np.asarray(pred,dtype=np.int64);prediction_path=dest/f'predictions/{digest}.npz'
            np.savez_compressed(prediction_path,image_ids=image_ids,labels=labels,predictions=predictions,correct=predictions==labels)
            correct=int(np.sum(predictions==labels));evaluated[digest]={'correct':correct,'samples':10000,'accuracy':correct/10000,'accuracy_percent':correct/100,'predictions_file':str(prediction_path.relative_to(ROOT)),'evaluation_seconds':time.perf_counter()-start,'canonical_source_file':row['file']}
        rows.append({**row,'validation_accuracy_percent':row['accuracy_percent'],**evaluated[digest],'split':'test','same_file_hash_prediction_reuse':same_file_reuse})
        write(dest/'progress.json',{'logical_models_complete':len(rows),'unique_models_evaluated':len(evaluated),'expected_logical_models':len(freeze['models']),'expected_unique_models':freeze['unique_file_hashes'],'at_unix':time.time()})
        print('OFFICIAL_TEST_MODEL_COMPLETE',len(rows),len(evaluated),row['role'],row['training_seed'],flush=True)
    for row in rows:
        refrole={'B':'A','D':'C','E':'E_shadow'}.get(row['role'])
        row['own_FP32_loss_pp']=None
        if refrole:
            ref=next(r for r in rows if r['role']==refrole and r['training_seed']==row['training_seed'])
            row['own_FP32_loss_pp']=(ref['correct']-row['correct'])/100
    assert len(evaluated)==freeze['unique_file_hashes']
    write(dest/'model_results.json',rows)
    write(dest/'COMPLETE.json',{'status':'OFFICIAL_TEST_PREDICTIONS_COMPLETE_ONCE','logical_models':len(rows),'unique_files_evaluated_once':len(evaluated),'model_results_sha256':sha(dest/'model_results.json'),'dataset_sha256':data_sha,'finished_unix':time.time(),'settings_changed_after_test':False,'stage2_started':False})

    test=rows
    fields=['role','training_seed','sampling_seed','additional_epochs','condition','samples','correct','accuracy_percent','own_FP32_loss_pp','same_file_hash_prediction_reuse','file','sha256','predictions_file']
    with (STAGE/'results/official_test_accuracy.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader();writer.writerows({k:r.get(k) for k in fields} for r in test)

if __name__=='__main__':main()
