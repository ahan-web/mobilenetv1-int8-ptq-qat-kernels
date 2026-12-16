import csv,math,time
from pathlib import Path
import tensorflow as tf
from core import safe_output,atomic_json,sha
from training_plan import contract,learning_rate,validate_complete_history


class EpochLedger(tf.keras.callbacks.Callback):
 """Record every epoch, including validation and LR; never set stop_training."""
 def __init__(self,output_dir,stage,role):
  super().__init__();self.stage=stage;self.role=role;self.contract=contract(stage,role);self.path=safe_output(Path(output_dir)/'history.csv');self.rows=[]
 def on_train_begin(self,logs=None):
  if self.path.exists():raise FileExistsError('Use a new run folder; do not overwrite history')
 def on_epoch_begin(self,epoch,logs=None):
  if epoch>=self.contract['epochs']:raise RuntimeError('Fixed epoch budget exceeded')
  self.model.weights[0].numpy();self.start=time.perf_counter();self.validation_seconds=0.;self.used=float(tf.keras.backend.get_value(self.model.optimizer.learning_rate))
 def on_test_begin(self,logs=None):self.validation_start=time.perf_counter()
 def on_test_end(self,logs=None):self.validation_seconds+=time.perf_counter()-self.validation_start
 def on_epoch_end(self,epoch,logs=None):
  self.model.weights[0].numpy();wall=time.perf_counter()-self.start
  required=['loss','accuracy','val_loss','val_accuracy']
  if logs is None or any(k not in logs for k in required):raise ValueError('Train and validation metrics are required every epoch')
  row={'epoch':epoch+1,**{k:float(logs[k]) for k in required},'learning_rate_used':self.used,'optimizer_updates':int(self.model.optimizer.iterations.numpy()),'epoch_wall_seconds':wall,'validation_seconds':self.validation_seconds,'train_input_seconds':max(0.,wall-self.validation_seconds)}
  if not all(math.isfinite(v) for v in row.values()):raise RuntimeError('Nonfinite run is a failure, not early-stopping completion')
  self.rows.append(row)
  with self.path.open('a',newline='') as f:
   writer=csv.DictWriter(f,fieldnames=list(row))
   if len(self.rows)==1:writer.writeheader()
   writer.writerow(row)
 def on_train_end(self,logs=None):
  diagnostics=validate_complete_history(self.stage,self.role,self.rows)
  path=self.path.parent/('last.weights.h5' if self.role=='qat' else 'last.keras')
  if self.role=='qat':self.model.save_weights(path)
  else:self.model.save(path)
  atomic_json(self.path.parent/'fixed_budget_complete.json',{'contract':self.contract,'diagnostics':diagnostics,'history_sha256':sha(self.path),'report_model':path.name,'report_model_sha256':sha(path),'model_selection':'last_epoch_not_best_validation'})
