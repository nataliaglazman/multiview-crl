"""Writes job390.sh from stage 386's job: same pins, same folders, this stage's files."""
import hashlib, re
pins = re.search(r"for pair in (.*?); do", open("../stage386/job386.sh").read()).group(1).split()
keep = [p for p in pins if not p.startswith(("stage386/", "stage156/", "stage179/", "stage225/", "stage226/", "stage232/", "stage263/", "stage320/", "stage322/", "stage361/"))]
sha = lambda f: hashlib.sha256(open(f, "rb").read()).hexdigest()[:12]
mine = [f"stage390/{f}:{sha(f)}" for f in ("RULES.md", "join390.py", "ways386.py", "codes390.json", "measures371.json")]
open("job390.sh", "w").write(r'''#!/bin/bash
# Stage 390, ONE CPU job (rules: RULES.md): reads the saved whole-brain codes, repeats stage 313's readings, then the one reader. Nothing is trained.
# Group results only; refuses to finish if an output holds a subject ID. Always exits 0; the last line says how it ended. A restarted pod keeps finished steps.
set -uo pipefail
cd "$(dirname "$0")/../../.." || exit 0
D=out/burden_feasibility_20261102
A=$D/adni O=$D/adni/stage390 H=$D/stage390 JOBS=8
stop() { echo "$(date '+%F %T') JOB FAILED: $*"; exit 0; }
for pair in @PINS@; do
    [ "$(sha256sum "$D/${pair%%:*}" 2> /dev/null | cut -c1-12)" = "${pair##*:}" ] || stop "${pair%%:*} is not ${pair##*:}"
done
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH=$H:$D/stage304/quick:$D/stage281:$D/stage260:$D/stage251:$D/stage187:$D/stage90:$D:out/regional_pilot_20261028/shim:.
IN=(--adni "$A" --anchors "$A/stage105/anchors.csv" --freesurfer "$A/stage138/freesurfer.csv" --manifest "$A/bank_n4_64/manifest.csv" --jobs $JOBS)
mkdir -p "$O/logs"; echo "$(date '+%F %T') START stage 390"
[ -s "$O/gate.json" ] || python "$H/join390.py" gate "$O/gate.json" "${IN[@]}" > "$O/logs/gate.log" 2>&1 || stop "gate: $(tail -n 1 "$O/logs/gate.log" | cut -c1-200)"
echo "$(date '+%F %T') gate done"
[ -s "$O/read.npz" ] || python "$H/join390.py" read "$O/read.npz" --gate "$O/gate.json" "${IN[@]}" > "$O/logs/read.log" 2>&1 || stop "read: $(tail -n 1 "$O/logs/read.log" | cut -c1-200)"
echo "$(date '+%F %T') read done"
python "$H/join390.py" rule "$O/gate.json" "$O/read.npz" --out "$O/rule.txt" --json "$O/result.json" > "$O/logs/rule.log" 2>&1 || stop "rule: $(tail -n 1 "$O/logs/rule.log" | cut -c1-200)"
for f in "$O"/*.json "$O"/*.txt "$O"/logs/*.log; do
    if grep -qaE '[0-9]{3}_S_[0-9]{3,5}' "$f"; then stop "$f holds a subject ID"; fi
done
echo "$(date '+%F %T') JOB DONE"
'''.replace("@PINS@", " ".join(mine + keep)))
