#!/bin/bash
# Stage 479 (rules: RULES.md), the job without a graphics card: readings, changes, bias, and both second programs. Nothing is trained.   bash out/burden_feasibility_20261102/stage479/job_score479.sh
# Files with one row a person stay in adni/stage479 on the cluster. Always exits 0; the last line says how it ended. A pod that is started again keeps the pieces that are done.
set -uo pipefail
cd "$(dirname "$0")/../../.." || exit 0
export D=out/burden_feasibility_20261102
export A=$D/adni O=$D/adni/stage479 H=$D/stage479
say() { echo "$(date '+%F %T') $*"; }
stop() { say "JOB FAILED: $*"; exit 0; }
clean() { # refuse an output that names a person
    local n; n=$(cat "$@" 2> /dev/null | grep -a -c -E '[0-9]{3}_S_[0-9]{3,5}|sub-[0-9A-Za-z]|ses-[0-9A-Za-z]|EPAD[0-9]{3}' || true)
    [ "$n" = 0 ] || stop "the outputs hold a subject ID ($n lines)"
}
mkdir -p "$O/logs" || stop "no folder"
[ -e "$O/DONE_score" ] && { say "JOB DONE scoring (done before this start)"; exit 0; }
(cd "$H" && sha256sum -c --quiet frozen.sha256) || stop "a frozen file changed"
(cd "$A" && sha256sum -c --quiet "$OLDPWD/$H/inputs479.sha256") || stop "an input changed"
export PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore PYTHONDONTWRITEBYTECODE=1 MALLOC_MMAP_MAX_=0 MALLOC_TRIM_THRESHOLD_=100000000000
say "START stage 479 scoring on $(hostname); rules sha256 $(sha256sum "$H/RULES.md" | cut -c1-12)"
sha256sum -c --quiet "$H/shared479.sha256" 2> /dev/null || python - "$H/shared479.sha256" <<'END' || stop "a shared program changed"
import hashlib, sys
bad = [p for s, p in (x.split() for x in open(sys.argv[1])) if not hashlib.sha256(open(p, "rb").read()).hexdigest().startswith(s)]
print("changed:", bad) if bad else None
sys.exit(bool(bad))
END
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
export PYTHONPATH=$H:$D/stage431c:$D/stage425:$D/stage406:$D/stage400:$D/stage384:$D/stage376:$D/stage371:$D/stage375:$D/stage344:$D/stage339:$D/stage328:$D/stage331:$D/stage323:$D/stage318:$D/stage317:$D/stage305:$D/stage304/quick:$D/stage281:$D/stage260:$D/stage251:$D/stage187:$D/stage208:$D/stage90:$D:out/regional_pilot_20261028/shim:.:$A/stage115/vendor
python - <<'END' || stop "a module comes from another place"
import importlib
for m, d in {"score479": "stage479", "score463": "stage479", "netlist": "stage479", "change479": "stage479", "words479": "stage479", "score431": "stage431c", "score425": "stage425", "read384": "stage384", "ways323": "stage323", "bias304": "quick", "panel_check": "stage90", "score260": "stage260"}.items():
    f = importlib.import_module(m).__file__
    assert f.split("/")[-2] == d, (m, f)
END
[ -z "${S425_STUDIES:-}" ] || [ -n "${S479_TRIAL:-}" ] || stop "a setting of the tests is on"
[ -e "$O/DONE_export" ] || stop "the export has not ended well"
SIDE=${S479_SIDE:-12}
step() { # NAME PROGRAM ARGS...
    local n=$1; shift
    python "$H/$1" "${@:2}" > "$O/logs/$n.log" 2>&1 || { clean "$O/logs/$n.log"; stop "$n: $(tail -n 1 "$O/logs/$n.log" | cut -c1-250)"; }
    clean "$O/logs/$n.log"; say "$n: $(tail -n 1 "$O/logs/$n.log" | cut -c1-200)"
}
step read score479.py read "$O" --adni "$A" --jobs "$SIDE"
step result score479.py result "$O" --adni "$A" > /dev/null
say "the volumes are read"
step changes change479.py read "$O" --adni "$A" --jobs "$SIDE"
step answer answer479.py "$O"
say "bias and the second programs side by side"
python "$H/recount463.py" "$O" "$A" readings $((SIDE / 3 > 0 ? SIDE / 3 : 1)) > "$O/logs/recount.log" 2>&1 & one=$!
python "$H/recount479.py" "$O" "$A" $((SIDE / 3 > 0 ? SIDE / 3 : 1)) > "$O/logs/recount_changes.log" 2>&1 & two=$!
step bias score479.py bias "$O" --adni "$A" --jobs $((SIDE * 2 / 3 > 0 ? SIDE * 2 / 3 : 1))
step biasresult score479.py biasresult "$O" --adni "$A"
wait $one; wait $two
python "$H/recount463.py" "$O" "$A" bias > "$O/logs/recount_bias.log" 2>&1
bad=""
for n in recount recount_changes recount_bias; do clean "$O/logs/$n.log"; [ "$(tail -n 1 "$O/logs/$n.log")" = "RECOUNT AGREES" ] && say "$n: the second program agrees" || { say "$n: $(tail -n 1 "$O/logs/$n.log" | cut -c1-200)"; bad="$bad $n"; }; done
clean "$O"/{known,way,result,bias,answer}.json "$O"/{rule,bias,answer}.txt "$O/measures.csv"
[ -z "$bad" ] || stop "everything ran; the second program does not agree:$bad"
touch "$O/DONE_score"; say "JOB DONE scoring, the second programs agree"
