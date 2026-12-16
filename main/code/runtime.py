import os,sys
from pathlib import Path
M=Path(__file__).resolve().parents[1];R=M.parent
def setup(gpu=False):
 os.environ.update(TF_USE_LEGACY_KERAS='1',TF_DETERMINISTIC_OPS='1',TF_ENABLE_ONEDNN_OPTS='0',CUBLAS_WORKSPACE_CONFIG=':4096:8',PYTHONDONTWRITEBYTECODE='1',TF_CPP_MIN_LOG_LEVEL='1',CUDA_VISIBLE_DEVICES='0' if gpu else '-1')
 for k,n in [('TMPDIR','tmp'),('CUDA_CACHE_PATH','cuda'),('XDG_CACHE_HOME','cache'),('KERAS_HOME','keras'),('MPLCONFIGDIR','mpl')]:
  p=M/'runtime'/n;p.mkdir(parents=True,exist_ok=True);os.environ[k]=str(p)
 def audit(event,args):
  if event=='open' and isinstance(args[0],(str,bytes)):
   name=os.fsdecode(args[0]);mode=args[1];flags=args[2] if len(args)>2 else 0
   if 'test_batch' in name or '/official_test/' in name:raise RuntimeError('OFFICIAL_TEST_ACCESS_FORBIDDEN')
   writing=(isinstance(mode,str) and any(k in mode for k in 'wax+')) or (isinstance(flags,int) and flags&(os.O_WRONLY|os.O_RDWR|os.O_CREAT))
   if writing and name not in [os.devnull] and not Path(name).resolve().is_relative_to(M):raise RuntimeError('WRITE_OUTSIDE_MAIN '+name)
 sys.addaudithook(audit)
def configure(tf):
 tf.config.threading.set_intra_op_parallelism_threads(8);tf.config.threading.set_inter_op_parallelism_threads(2)
 for d in tf.config.list_physical_devices('GPU'):tf.config.experimental.set_memory_growth(d,True)
 tf.config.experimental.enable_op_determinism();tf.config.experimental.enable_tensor_float_32_execution(False);tf.keras.mixed_precision.set_global_policy('float32')
def guard():
 from core import sha
 assert sha(M/'spec/frozen.json')==(M/'spec/frozen.sha256').read_text().strip()
