"""Fills in the job files: the stage's folder name and the checksums of the files each job runs.   python make_jobs.py STAGE OUT_FOLDER"""
import hashlib
import re
import shutil
import sys
from pathlib import Path

H, stage, out = Path(__file__).resolve().parent, sys.argv[1], Path(sys.argv[2])
C = Path("/home/ng24/projects/multiview-crl/out/burden_feasibility_20261102/causal")
FILES = ("sides.py", "score_pilot.py", "beside_pilot.py", "recount393.py", "RULES.md")
sha = lambda f: hashlib.sha256(Path(f).read_bytes()).hexdigest()[:12]
out.mkdir(parents=True, exist_ok=True)
fill = {f"@{f}@": sha(H / f) for f in FILES} | {"@bias304@": sha(C / "stage304/quick/bias304.py"), "@ways323@": sha(C / "stage323/ways323.py"), "@stage@": stage}
for f in FILES:
    shutil.copy(H / f, out / f)
for f in ("job_train.sh", "job_score.sh"):
    text = (H / f).read_text()
    for a, b in fill.items():
        text = text.replace(a, b)
    assert not re.search(r"@[\w.]+@", text), f
    (out / f).write_text(text)
print("filled in for", stage, "in", out)
