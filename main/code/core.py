import hashlib,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def sha(p):
 h=hashlib.sha256()
 with Path(p).open("rb") as f:
  for b in iter(lambda:f.read(1048576),b""):h.update(b)
 return h.hexdigest()
def atomic_json(p,obj):
 p=Path(p).resolve();assert p.is_relative_to(ROOT);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix(p.suffix+".partial");tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False));tmp.replace(p)
