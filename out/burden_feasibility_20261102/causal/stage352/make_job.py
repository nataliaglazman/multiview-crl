"""Stage 352: writes job_score352.sh: stage 339's job with this stage's parts; the same helper files and tables are checked, and stage 344's saved parts too."""
import hashlib
import re
import sys
from pathlib import Path

H = Path(__file__).resolve().parent
sha = lambda f: hashlib.sha256((H.parent / f).read_bytes()).hexdigest()[:12]
t = (H.parent / "stage339/job_s339.sh").read_text()
assert sha("stage339/job_s339.sh") == sys.argv[1]
parts = sys.argv[2]


def put(a, b, n=1):
    global t
    assert t.count(a) == n, (a, t.count(a))
    t = t.replace(a, b)


head = t.index("set -uo pipefail")
t = """#!/bin/bash
# Stage 352 (rules: causal/stage352/NOTES.md): joins the 16 region autoencoders' codes, then bias, reading and causal graphs against the saved codes. One CPU job, nothing trained; written
# by make_job.py from stage 339's job. Writes adni/stage352/: group results and, for the cluster only, the joined codes. It refuses to finish if an output holds a subject ID.
# Always exits 0; the last line says how it ended. A pod that is started again keeps the parts that are done.
#   bash out/burden_feasibility_20261102/stage352/job_score352.sh
""" + t[head:]
t = t.replace("ONE-MM TEST", "SCORING")
put("O=$D/adni/stage339", "O=$D/adni/stage352")
put("export PYTHONPATH=$D/stage339:", f"check $D/stage352/one352.py {sha('stage352/one352.py')}\n[ \"$(ls \"$O\"/DONE_F16_g??_s42 | wc -l)\" = 16 ] || stop \"not every region is trained\"\nexport PYTHONPATH=$D/stage352:$D/stage339:")
put("stage 339 one-mm test on", "stage 352 scoring on")
put("{'one339': 'stage339'", "{'one352': 'stage352', 'score305': 'stage305', 'one339': 'stage339'")
put('mkdir -p "$O/logs" "$O/parts"\n', 'mkdir -p "$O/logs" "$O/parts"\npython "$D/stage352/one352.py" regions --adni "$A" > "$O/logs/regions.log" 2>&1 || stop "regions: $(tail -n 1 "$O/logs/regions.log" | cut -c1-200)"\n')
put('python "$D/stage339/one339.py" "$1" "$T/$f.npz"', 'python "$D/stage352/one352.py" "$1" "$T/$f.npz"')
put('parts() { python "$D/stage339/one339.py" list; }', 'parts() { python "$D/stage352/one352.py" list; }')
put("= 68 ]", f"= {parts} ]")
put('python "$D/stage339/one339.py" join', 'python "$D/stage352/one352.py" join')
put('python "$D/stage339/one339.py" rule', 'python "$D/stage352/one352.py" rule')
put('n=$(cat "$O/result.json" "$O"/logs/*.log |', 'n=$(cat "$O/result.json" "$O"/curves/*.json "$O"/logs/*.log |')
(H / "job_score352.sh").write_text(t)
