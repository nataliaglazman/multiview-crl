"""Writes stage 382's two job scripts from their templates, with the checksums of everything they run.   python make_jobs382.py SE_PARTS_SHA"""
import hashlib
import re
import sys
from pathlib import Path

H = Path(__file__).resolve().parent
PIN = r"stage[0-9]+/[\w./]+:[0-9a-f]{12}"
sha = lambda f: hashlib.sha256(Path(f).read_bytes()).hexdigest()[:12]
mine = lambda *names: [f"stage382/{n}:{sha(H / n)}" for n in names]
old_train = re.findall(PIN, (H.parent / "stage364/job_train364.sh").read_text())
old_read = re.findall(PIN, (H.parent / "stage364/job_score364.sh").read_text())
checks = re.findall(r"^check (\S+) ([0-9a-f]{12})", (H.parent / "stage371/job371.sh").read_text(), re.M)
score = [f"{p.replace('$A', 'adni').replace('$D/', '')}:{h}" for p, h in checks if not p.startswith("eval/")]
train = [x for x in old_train if not x.startswith(("stage353/", "stage301/warm.py"))] + mine("warm.py", "whole382.py", "cubes382.py", "match382.py", "score382.py")
read = sorted(set([x for x in old_read if "recount364" not in x] + score)) + mine("score382.py", "bias382.py", "recount382.py")
assert len({x.split(":")[0] for x in read}) == len(read) and len({x.split(":")[0] for x in train}) == len(train) and len(old_train) > 20 and len(checks) > 60
wrap = lambda pins: " \\\n    ".join(" ".join(pins[i : i + 5]) for i in range(0, len(pins), 5))
evals = wrap([f"{p}:{h}" for p, h in checks if p.startswith("eval/")])
for name, put in (("job_train382", {"@TRAIN_PINS@": wrap(train)}), ("job_score382", {"@SCORE_PINS@": wrap(read), "@EVAL_PINS@": evals, "@SE_PARTS@": sys.argv[1]})):
    text = (H / f"{name}.template").read_text()
    for key, value in put.items():
        assert text.count(key) == 1, key
        text = text.replace(key, value)
    (H / f"{name}.sh").write_text(text)
    print("wrote", f"{name}.sh", sha(H / f"{name}.sh"), len(re.findall(PIN, text)), "pins")
