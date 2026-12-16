"""Pure fixed-budget contracts and descriptive trends. No TensorFlow, training, or data loading."""
import math
from pathlib import Path
import yaml
ROOT=Path(__file__).resolve().parents[1]

def load_spec():return yaml.safe_load((ROOT/'spec/final_frozen.yaml').read_text())

def contract(stage,role):
 if stage!='stage1' or role not in ['baseline','ordinary','qat']:raise ValueError((stage,role))
 s=load_spec();c=s['training_stages'][stage];n=c['baseline_epochs'] if role=='baseline' else c['additional_epochs'];steps=math.ceil(s['data']['train_count']/s['baseline']['batch_size'])
 return {'stage':stage,'role':role,'epochs':n,'steps_per_epoch':steps,'total_updates':steps*n,'report_epoch':n,'report_policy':'last_epoch','early_stopping':False,'device':'GPU' if role=='baseline' else 'CPU'}

def learning_rate(role,epoch_zero_based):
 if epoch_zero_based<0:raise ValueError('negative epoch')
 if role=='baseline':
  for segment in load_spec()['baseline']['learning_rate_policy']['segments']:
   if segment['first_epoch']<=epoch_zero_based+1<=segment['last_epoch']:return float(segment['learning_rate'])
  raise ValueError('epoch outside fixed200 budget')
 if role in ['ordinary','qat']:return float(load_spec()['routes']['additional_training']['learning_rate'])
 raise ValueError(role)

def validate_complete_history(stage,role,rows):
 c=contract(stage,role)
 if len(rows)!=c['epochs']:raise ValueError('Incomplete fixed-budget history cannot be a completed model')
 for i,row in enumerate(rows):
  if int(row['epoch'])!=i+1 or int(row['optimizer_updates'])!=(i+1)*c['steps_per_epoch']:raise ValueError('Epoch/update mismatch')
  for metric in ['loss','accuracy','val_loss','val_accuracy','learning_rate_used']:
   if not math.isfinite(float(row[metric])):raise ValueError('Nonfinite metric')
  if not math.isclose(float(row['learning_rate_used']),learning_rate(role,i),rel_tol=1e-5,abs_tol=1e-12):raise ValueError('Learning-rate schedule mismatch')
 return {'report_epoch':c['epochs'],'lowest_val_loss_epoch':min(rows,key=lambda r:float(r['val_loss']))['epoch'],'highest_val_accuracy_epoch':max(rows,key=lambda r:float(r['val_accuracy']))['epoch'],'best_epochs_are_diagnostics_only':True}
