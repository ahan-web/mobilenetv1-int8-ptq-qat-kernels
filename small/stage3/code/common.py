import hashlib, json, os, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
STAGE = ROOT / 'stage3'
PROTOCOL = STAGE / 'spec/validation_protocol.json'

def read(path): return json.loads(Path(path).read_text())
def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''): h.update(chunk)
    return h.hexdigest()

def write(path, data):
    path = Path(path).resolve()
    assert path.is_relative_to(STAGE)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.partial')
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    temp.replace(path)

def guard(protocol_sha):
    if sha(PROTOCOL) != protocol_sha: raise RuntimeError('VALIDATION_PROTOCOL_CHANGED')

def setup_environment():
    os.environ.update(CUDA_VISIBLE_DEVICES='-1', TF_DETERMINISTIC_OPS='1', PYTHONDONTWRITEBYTECODE='1', TF_CPP_MIN_LOG_LEVEL='2', MPLBACKEND='Agg')
    for key, name in [('TMPDIR','tmp'),('CUDA_CACHE_PATH','cuda_cache'),('XDG_CACHE_HOME','cache'),('MPLCONFIGDIR','mpl_cache'),('KERAS_HOME','keras_home')]:
        path = STAGE / 'runtime' / name
        path.mkdir(parents=True, exist_ok=True)
        os.environ[key] = str(path)

def protected(path):
    path = Path(path)
    expected = read(STAGE / 'spec/official_inputs.json')['stage1_files'][str(path.relative_to(ROOT / 'stage1'))]
    assert sha(path) == expected, 'PROTECTED_INPUT_CHANGED ' + str(path)
    return path
