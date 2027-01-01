"""Stage 345: writes job_score345.sh with the first 12 characters of the sha256 of every project file that the scoring loads (found by loading it here).

  PYTHONPATH=<as in the job, local folders> python make_score345.py CAUSAL_FOLDER REPO
"""
import hashlib
import sys
from pathlib import Path

causal, repo = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
here = Path(__file__).resolve().parent
sys.path.insert(0, str(here))
import code_to_code  # noqa: E402, F401  (score345.py loads these when it reads)
import core281  # noqa: E402, F401
import panel_check  # noqa: E402, F401
import score260  # noqa: E402, F401
import score305  # noqa: E402, F401
import score345  # noqa: E402, F401
import spot340  # noqa: E402, F401
import spots343  # noqa: E402, F401

D, study = "out/burden_feasibility_20261102", causal.parent
IN_STAGE90 = ("chart_check.py", "panel_check.py", "pool_check.py")  # on the cluster these three lie in stage90/, with the same text
BANK = "36221d298b6e"  # the cluster's bank.py: git 62f8dd47, before an option for made-up scans was added here; earlier jobs check it too
checks = {}
for name, m in list(sys.modules.items()):
    f = getattr(m, "__file__", None)
    f = Path(f).resolve() if f else None
    if name in ("__main__", "__mp_main__") or f is None or not f.is_file() or repo not in f.parents:
        continue
    if causal in f.parents:
        at = f"{D}/{f.relative_to(causal)}"
    elif f.parent == study:
        at = f"{D}/stage90/{f.name}" if f.name in IN_STAGE90 else f"{D}/{f.name}"
    else:
        at = str(f.relative_to(repo))
    checks[at] = f
checks[f"{D}/stage345/recount345.py"] = here / "recount345.py"
lines = "\n".join(f"check {at} {BANK if at == f'{D}/bank.py' else hashlib.sha256(f.read_bytes()).hexdigest()[:12]}" for at, f in sorted(checks.items()))
text = r"""#!/bin/bash
# Stage 345 (rules: causal/stage345/NOTES.md), one CPU job after the training: the amount read from the codes of every saved step, the rules, the recount. Nothing is trained.
# Written by make_score345.py. Writes adni/stage345/: group results only; it refuses to finish if an output holds a subject ID. Always exits 0, because a non-zero exit makes
# Run:ai start the pod again; the last line says how it ended. A pod that is started again keeps the parts that are done.
#   bash out/burden_feasibility_20261102/stage345/job_score345.sh
set -uo pipefail
cd "$(dirname "$0")/../../.." || exit 0
D=out/burden_feasibility_20261102; A=$D/adni O=$D/adni/stage345 S=$D/stage345
JOBS=${S345_JOBS:-24}  # one thread each
stop() { echo "$(date '+%F %T') JOB FAILED: $*"; exit 0; }
check() { [ "$(sha256sum "$1" 2> /dev/null | cut -c1-12)" = "$2" ] || stop "$1 is not the checked $2"; }
@checks@
[ -e "$O/DONE_score" ] && { echo "$(date '+%F %T') JOB DONE score (before this start)"; exit 0; }
[ -e "$O/DONE_plant" ] || stop "the spots are not drawn"
for s in 42 1 2 3 4; do for c in sharp_alike blurred_alike sharp_random blurred_random; do [ -e "$O/DONE_${c}_s$s" ] || stop "$c seed $s is not trained"; done; done
echo "$(date '+%F %T') START stage 345, the scoring, on $(hostname)"
export PYTHONPATH=$S:$D/stage343:$D/stage340:$D/stage330:$D/stage317:$D/stage305:$D/stage281:$D/stage260:$D/stage222:$D/stage251:$D/stage187:$D/stage288:$D/stage90:$D:out/regional_pilot_20261028/shim:.
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PYTHONWARNINGS=ignore OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 A O S
mkdir -p "$O/parts" "$O/logs"
rm -f "$O"/parts/*.tmp.npz
list=$(python $S/score345.py list) || stop "no list of parts"
[ "$(wc -l <<< "$list")" = 24 ] || stop "$(wc -l <<< "$list") parts instead of 24"
one() { [ -e "$O/parts/$1.npz" ] && return; python "$S/score345.py" read "$O/parts/$1.tmp.npz" "$1" --adni "$A" > "$O/logs/read_$1.log" 2>&1 && mv "$O/parts/$1.tmp.npz" "$O/parts/$1.npz"; }
export -f one
xargs -P "$JOBS" -I{} bash -c 'one {}' <<< "$list"
for p in $list; do [ -e "$O/parts/$p.npz" ] || stop "part $p: $(tail -n 1 "$O/logs/read_$p.log" | cut -c1-200)"; done
echo "$(date '+%F %T') the 24 parts are read"
python $S/score345.py rule "$O/result.json" --adni $A --parts "$O/parts" --reads ${S345_READS:-$A/stage343/read.json} --plant "$O/plant.json" > "$O/rule.txt" 2> "$O/logs/rule.log" || stop "rule: $(tail -n 1 "$O/logs/rule.log" | cut -c1-200)"
if grep -q '^NOTHING IS READ' "$O/rule.txt"; then cat "$O/rule.txt"; stop "a gate does not pass"; fi
python $S/recount345.py "$O/result.json" --adni $A --procs "$JOBS" > "$O/logs/recount.log" 2>&1
grep -qx 'RECOUNT AGREES' "$O/logs/recount.log" || { tail -n 5 "$O/logs/recount.log" | cut -c1-300; stop "the recount disagrees"; }
[ "$(cat "$O"/result.json "$O"/rule.txt "$O"/logs/*.log "$O"/curves/*.json | grep -a -c -E '[0-9]{3}_S_[0-9]{3,5}')" = 0 ] || stop "an output holds a subject ID"
touch "$O/DONE_score"
echo "$(date '+%F %T') JOB DONE score"
""".replace("@checks@", lines)
(here / "job_score345.sh").write_text(text)
print("job_score345.sh:", len(checks), "files checked;", ", ".join(sorted({Path(x).parent.name for x in checks})))
