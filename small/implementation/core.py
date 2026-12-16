import hashlib,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def safe_output(path):
 path=Path(path).resolve()
 if not path.is_relative_to(ROOT):raise ValueError('All outputs must remain in the experiment directory')
 path.parent.mkdir(parents=True,exist_ok=True)
 return path

def atomic_json(path,obj):
 p=safe_output(path);tmp=p.with_suffix(p.suffix+'.partial');tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False));tmp.replace(p)
def sha(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for b in iter(lambda:f.read(1048576),b''):h.update(b)
 return h.hexdigest()
