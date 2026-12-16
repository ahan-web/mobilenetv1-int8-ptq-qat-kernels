from runtime import M,R,setup,guard
setup(False)
import json,hashlib
from pathlib import Path
from core import atomic_json as put,sha
read=lambda p:json.loads(Path(p).read_text())
def model_set(epochs,catalogue):
 rows=[r for r in catalogue if r['role'] in ['A','B'] or r['additional_epochs']==epochs]
 assert len(rows)==36
 return rows
