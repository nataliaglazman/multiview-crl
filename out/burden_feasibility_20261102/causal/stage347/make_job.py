"""Writes job_s347.sh from stage 328's job: its checks of the study's scripts and tables, this stage's files and the saved 512-unit parts (remote_parts.txt)."""
import hashlib
import re
from pathlib import Path

sha = lambda f: hashlib.sha256(Path(f).read_bytes()).hexdigest()[:12]
old = Path("../stage328/job_s328.sh").read_text()
code = [x for x in old.splitlines() if x.startswith("check $D/")]
tables = [x for x in old.splitlines() if re.match(r"check \$A/(stage105|stage138|bank_n4_64)/", x)]
saved = [f"check $A/{p} {s}" for s, p in (x.split() for x in Path("remote_parts.txt").read_text().splitlines()) if not p.startswith("..")]
assert len(saved) == 42 and len(tables) == 3
head, rest = old.split("set -uo pipefail", 1)
setup = "set -uo pipefail" + rest.split("check $D/stage328/pairs328.py")[0].replace("adni/stage328", "adni/stage347").replace("PAIRS TEST", "WIDTH TEST")
tail = rest[rest.index("export PYTHONPATH="):]
tail = tail.replace("export PYTHONPATH=$D/stage328:", "export PYTHONPATH=$D/stage347:$D/stage328:").replace("stage 328 pairs test", "stage 347 width test").replace('want = {"pairs328"', 'want = {"widths347": "stage347", "pairs328"')
tail = tail.replace("$D/stage328/pairs328.py", "$D/stage347/widths347.py").replace("PAIRS TEST", "WIDTH TEST").replace("= 311 ]", "= 318 ]")
tail = tail.replace("one() { # COMMAND KIND HOW CHUNK", "one() { # KIND HOW CHUNK").replace("f=$1_$2_$3_${4/\\//of}", "f=$1_$2_${3/\\//of}")
tail = tail.replace('widths347.py" "$1" "$T/$f.npz" --kind "$2" --how "$3" --chunk "$4"', 'widths347.py" bias "$T/$f.npz" --kind "$1" --how "$2" --chunk "$3"').replace("list; } # COMMAND KIND HOW CHUNK", "list; } # KIND HOW CHUNK")
top = """#!/bin/bash
# Stage 347 part B (rules: causal/stage347/NOTES.md): how the bias left on ADNI changes with the code's width, 512 to 8 units, on the saved 2 mm codes of stage 288.
# One CPU job, nothing trained. Writes adni/stage347/: group results only; it refuses to finish if an output holds a subject ID. Always exits 0, because a non-zero
# exit makes Run:ai start the pod again; the last line says how it ended. A pod that is started again keeps the parts that are done. Made by make_job.py from stage 328's job.
#   bash out/burden_feasibility_20261102/stage347/job_s347.sh
"""
mine = [f"check $D/stage347/{f} {sha(f)}" for f in ("widths347.py", "codes347.json")]
job = top + setup + "\n".join(mine + code + ["# the 512-unit codes' bias, saved by stages 323 and 328"] + saved + ["# the people and their measures"] + tables) + "\n" + tail
Path("job_s347.sh").write_text(job)
print(job.count("\ncheck $"), "files checked")
