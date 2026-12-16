import os, sys, json, hashlib, csv
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo

BASE = Path(__file__).resolve().parents[1]
KERNEL = os.environ['KERNEL']
assert KERNEL in ('builtin', 'xnn')
ROOT = BASE / KERNEL
OLD = BASE.parent
MAIN = OLD / 'main'
def now(): return datetime.now(ZoneInfo('Asia/Seoul')).isoformat()
def read(p): return json.loads(Path(p).read_text())
def put(p, obj):
    p = Path(p); p.parent.mkdir(parents=True, exist_ok=True)
    t = p.with_suffix(p.suffix+'.partial')
    t.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False)); t.replace(p)
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''): h.update(b)
    return h.hexdigest()
def status(text):
    print(now(), text, flush=True)
def setup(gpu=False):
    os.environ.update(TF_USE_LEGACY_KERAS='1',TF_DETERMINISTIC_OPS='1',TF_ENABLE_ONEDNN_OPTS='0',CUBLAS_WORKSPACE_CONFIG=':4096:8',PYTHONDONTWRITEBYTECODE='1',TF_CPP_MIN_LOG_LEVEL='2',CUDA_VISIBLE_DEVICES='0' if gpu else '-1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='8')
    for k,n in [('TMPDIR','tmp'),('CUDA_CACHE_PATH','cuda'),('XDG_CACHE_HOME','cache'),('KERAS_HOME','keras'),('MPLCONFIGDIR','mpl')]:
        p=ROOT/'runtime'/n;p.mkdir(parents=True,exist_ok=True);os.environ[k]=str(p)
    def audit(event,args):
        if event=='open' and isinstance(args[0],(str,bytes)):
            name=os.fsdecode(args[0]);mode=args[1];flags=args[2] if len(args)>2 else 0
            if 'test_batch' in name: raise RuntimeError('OFFICIAL_TEST_INPUT_FORBIDDEN')
            writing=(isinstance(mode,str) and any(k in mode for k in 'wax+')) or (isinstance(flags,int) and flags&(os.O_WRONLY|os.O_RDWR|os.O_CREAT))
            if writing and name not in [os.devnull] and not Path(name).resolve().is_relative_to(ROOT): raise RuntimeError('WRITE_OUTSIDE_EXPERIMENT '+name)
    sys.addaudithook(audit)
def configure(tf):
    tf.config.threading.set_intra_op_parallelism_threads(8);tf.config.threading.set_inter_op_parallelism_threads(2)
    for d in tf.config.list_physical_devices('GPU'): tf.config.experimental.set_memory_growth(d,True)
    tf.config.experimental.enable_op_determinism();tf.config.experimental.enable_tensor_float_32_execution(False);tf.keras.mixed_precision.set_global_policy('float32')
