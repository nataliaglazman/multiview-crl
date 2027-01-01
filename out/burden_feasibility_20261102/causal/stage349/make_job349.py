"""Stage 349: writes job_tiny349.sh with the first 12 characters of the sha256 of every project file that the test loads (found by loading it here), and where it lies.

  PYTHONPATH=<as in the job, local folders> python make_job349.py CAUSAL_FOLDER REPO READ.json PLACE.json        (stage 343's two files, as on the cluster)
"""
import hashlib
import importlib
import sys
from pathlib import Path

causal, repo, read, place = (Path(x).resolve() for x in sys.argv[1:5])
here = Path(__file__).resolve().parent
sys.path.insert(0, str(here))
NAMED = ("tiny349", "score345", "spots345", "spots343", "spot340", "again340", "window330", "ways323", "bias304", "both304", "core281", "score260", "score305", "code_to_code", "panel_check", "adni_anchors")
loaded = {m: Path(importlib.import_module(m).__file__).resolve() for m in NAMED}

D, study = "out/burden_feasibility_20261102", causal.parent
IN_STAGE90 = ("chart_check.py", "panel_check.py", "pool_check.py")  # on the cluster these three lie in stage90/, with the same text
BANK = "36221d298b6e"  # the cluster's bank.py: git 62f8dd47, before an option for made-up scans was added here; earlier jobs check it too
sha = lambda f: hashlib.sha256(Path(f).read_bytes()).hexdigest()[:12]


def there(f):
    """Where a file of this PC lies on the cluster."""
    if causal in f.parents:
        return f"{D}/{f.relative_to(causal)}"
    if f.parent == study:
        return f"{D}/stage90/{f.name}" if f.name in IN_STAGE90 else f"{D}/{f.name}"
    return str(f.relative_to(repo))


checks = {}
for name, m in list(sys.modules.items()):
    f = getattr(m, "__file__", None)
    f = Path(f).resolve() if f else None
    if name in ("__main__", "__mp_main__") or f is None or not f.is_file() or repo not in f.parents:
        continue
    checks[there(f)] = sha(f)
checks[f"{D}/bank.py"] = BANK if f"{D}/bank.py" in checks else None
checks = {at: s for at, s in checks.items() if s} | {f"{D}/stage349/recount349.py": sha(here / "recount349.py"), f"{D}/stage330/maps330.npz": sha(causal / "stage330/maps330.npz"),
                                                     f"{D}/adni/stage343/read.json": sha(read), f"{D}/adni/stage343/place.json": sha(place)}
lines = "\n".join(f"check {at} {s}" for at, s in sorted(checks.items()))
places = " ".join(f"{m}={Path(there(f)).parent.name}" for m, f in loaded.items())
text = r"""#!/bin/bash
# Stage 349 (rules: causal/stage349/NOTES.md), one CPU job, nothing is trained: what the labelled reader measures of the four tiny spots for every person, the bias left after
# each way of adjusting, the rules, and the second program. Written by make_job349.py. Writes adni/stage349/: group results only; what is measured per person stays in the pod's
# /tmp and goes with it. It refuses to finish if an output holds a subject ID. Always exits 0, because a non-zero exit makes Run:ai start the pod again; the last line says how
# it ended. A pod that is started again keeps the parts that are done.
#   bash out/burden_feasibility_20261102/stage349/job_tiny349.sh
set -uo pipefail
cd "$(dirname "$0")/../../.." || exit 0
D=out/burden_feasibility_20261102; A=$D/adni O=$D/adni/stage349 S=$D/stage349
JOBS=${S349_JOBS:-16}  # two threads each
stop() { echo "$(date '+%F %T') JOB FAILED: $*"; exit 0; }
check() { [ "$(sha256sum "$1" 2> /dev/null | cut -c1-12)" = "$2" ] || stop "$1 is not the checked $2"; }
@checks@
[ -e "$O/DONE" ] && { echo "$(date '+%F %T') JOB DONE tiny (before this start)"; exit 0; }
[ -e "$A/stage345/DONE_score" ] || stop "stage 345 is not scored"
echo "$(date '+%F %T') START stage 349 on $(hostname)"
export PYTHONPATH=$S:$D/stage345:$D/stage343:$D/stage340:$D/stage330:$D/stage323:$D/stage318:$D/stage304/quick:$D/stage317:$D/stage305:$D/stage281:$D/stage260:$D/stage222:$D/stage251:$D/stage187:$D/stage288:$D/stage90:$D:out/regional_pilot_20261028/shim:.
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PYTHONWARNINGS=ignore OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 A O S
python - @places@ <<'END' || stop "a module comes from another place"
import importlib, sys
for m, d in (x.split("=") for x in sys.argv[1:]):
    f = importlib.import_module(m).__file__
    assert f.split("/")[-2] == d, (m, f)
END
mkdir -p "$O/parts" "$O/logs"
rm -f "$O"/parts/*.tmp.npz
T=$(mktemp -d "${TMPDIR:-/tmp}/stage349.XXXXXX") || stop "no folder in /tmp"
export T
trap 'rm -rf "$T"' EXIT
OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 MKL_NUM_THREADS=16 python $S/tiny349.py readings "$T/readings.npz" "$O/reader.json" --adni $A --place $A/stage343/place.json --reads $A/stage343/read.json \
    > "$O/logs/readings.log" 2>&1 || stop "the labelled reader: $(tail -n 1 "$O/logs/readings.log" | cut -c1-200)"
echo "$(date '+%F %T') the labelled reader has read everyone"
list=$(python $S/tiny349.py list) || stop "no list of parts"
[ "$(wc -l <<< "$list")" = 69 ] || stop "$(wc -l <<< "$list") parts instead of 69"
one() { [ -e "$O/parts/$1.npz" ] && return; python "$S/tiny349.py" bias "$O/parts/$1.tmp.npz" "$1" --adni "$A" --readings "$T/readings.npz" > "$O/logs/bias_$1.log" 2>&1 && mv "$O/parts/$1.tmp.npz" "$O/parts/$1.npz"; }
export -f one
xargs -P "$JOBS" -I{} bash -c 'one {}' <<< "$list"
for p in $list; do [ -e "$O/parts/$p.npz" ] || stop "part $p: $(tail -n 1 "$O/logs/bias_$p.log" | cut -c1-200)"; done
echo "$(date '+%F %T') the 69 parts are done"
python $S/tiny349.py rule "$O/result.json" --parts "$O/parts" --group "$O/reader.json" > "$O/rule.txt" 2> "$O/logs/rule.log" || stop "rule: $(tail -n 1 "$O/logs/rule.log" | cut -c1-200)"
if grep -q '^NOTHING IS READ' "$O/rule.txt"; then cat "$O/rule.txt"; stop "a gate does not pass"; fi
OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 MKL_NUM_THREADS=16 PYTHONPATH= python $S/recount349.py "$O/result.json" --adni $A --readings "$T/readings.npz" > "$O/logs/recount.log" 2>&1
grep -qx 'RECOUNT DONE' "$O/logs/recount.log" || { tail -n 5 "$O/logs/recount.log" | cut -c1-300; stop "the second program does not agree"; }
[ "$(cat "$O"/*.json "$O"/rule.txt "$O"/logs/*.log | grep -a -c -E '[0-9]{3}_S_[0-9]{3,5}')" = 0 ] || stop "an output holds a subject ID"
touch "$O/DONE"
echo "$(date '+%F %T') JOB DONE tiny"
""".replace("@checks@", lines).replace("@places@", places)
(here / "job_tiny349.sh").write_text(text)
print("job_tiny349.sh:", len(checks), "files checked;", places)
