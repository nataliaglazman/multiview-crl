"""Stage 425, after the scoring job's crash: an extra measure that is 0 in everybody (GIF drew no white-matter lesion in AMIGO) is left out and changes nothing else.
usage: test_empty425.py FINISHED_WORLD OUT    the first is the finished folder of test_score425.py, made-up people only"""
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

import score425 as S

O, T = Path(sys.argv[1]), Path(sys.argv[2])
T.mkdir()
for d in ("codes", "bias", "gif", "bank"):
    (T / d).symlink_to(O / d)
for f in ("people.json", "keep.npy"):
    shutil.copy(O / f, T / f)
with np.load(O / "people.npz") as d:
    x = dict(d)
x["more"][:, 1] = 0
np.savez(T / "people.npz", **x)
p = S.People(T)
assert p.more_names == ["total grey matter"] and p.more.shape == (len(p.rows), 1)
subprocess.run([sys.executable, S.__file__, "read", str(T), "--jobs", "4"], check=True, stdout=subprocess.DEVNULL)
for c in (*S.CODES, "mix"):
    with np.load(O / f"parts/{c}.npz") as a, np.load(T / f"parts/{c}.npz") as b:
        assert set(a.files) == set(b.files) and b["more"].shape[1] == 1
        far = max(float(np.abs((a[k][:, :1] if k == "more" else a[k]) - b[k]).max()) for k in a.files)
        assert far < 1e-6, (c, far)  # rounding of the solver with one column less
old = json.loads((O / "result.json").read_text())
new = json.loads(json.dumps(S.result(T)))
gone = [k for part in ("readings", "leads") for k in old[part] if k not in new[part]]
assert len(gone) == 7 and all("white-matter lesions" in k for k in gone), gone
assert old["answers"] == new["answers"] and all(np.allclose(old["gaps"][k], new["gaps"][k], atol=1e-6) for k in old["gaps"])
said = subprocess.run([sys.executable, str(S.HERE / "recount425.py"), str(T), str(O / "gif"), str(O / "bank")], check=True, capture_output=True, text=True).stdout
assert said.strip().endswith("RECOUNT AGREES")
print("EMPTY EXTRA MEASURE: LEFT OUT, NOTHING ELSE CHANGES")
