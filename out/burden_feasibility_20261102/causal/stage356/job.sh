#!/bin/bash
# Test 1 (rules: RULES.md): one CPU job on the cluster, nothing trained. submit.sh puts this folder there and submits it.
#
#   bash job.sh checks                  writes the input files, then runs checks 1 to 3. No score is written or used
#   APPROVED=yes bash job.sh score      reads the real scores. Needs its own go-ahead, and refuses unless the checks passed
#
# Everything per person stays in adni/stageNNN/data on the cluster. Only adni/stageNNN/out and logs come back: counts, chances and
# shares. The job always exits 0, because any other exit makes Run:ai start it again. Its last line says how it ended.
set -uo pipefail
S=$(cd "$(dirname "$0")" && pwd)
cd "$S/../../.." || exit 0
D=out/burden_feasibility_20261102
A=$D/adni
O=$A/$(basename "$S")
STEP=${1:-}
stop() { echo "$(date '+%F %T') TEST 1 FAILED: $*"; exit 0; }
for pair in stage322/graph322.py:6ce140ecf5ff stage320/graph320.py:1e56f5a786cf stage263/score263.py:a3cffc96fee1 stage232/score232.py:430e7be60190 \
    stage226/score226.py:ced84a77793f stage225/score225.py:f23176914239 stage179/score179.py:79819b41b4bd stage156/region_adni.py:b17ff8214bdd \
    stage156/adni_anchors.py:da8b2c4ebbc8 stage156/adni_audit.py:c9dd99300fd3 stage156/code_to_code.py:161ddf192cb7 stage156/crop_gate.py:d4801e5f2af2 \
    stage156/name_content.py:fcbf9d40fcc7 stage156/own_parts.py:11daf0021267 stage156/shared_measures.py:bc51d9a6b49d stage156/more_labels.py:d340517cffae \
    stage156/biomarker_graph.py:b1cf8e46d59c stage156/adni_confounding.py:d63605f56b51 stage156/added_value.py:87aa5e98256d stage156/nuisance.py:a40e0127a372 \
    stage187/new_labels.py:44c450facc6a stage330/window330.py:4ae52d88c660 stage330/maps330.npz:2b634e72aabc; do
    [ "$(sha256sum "$D/${pair%%:*}" 2> /dev/null | cut -c1-12)" = "${pair##*:}" ] || stop "${pair%%:*} is not the checked ${pair##*:}"
done
export PYTHONPATH=$S:$D/stage322:$D/stage320:$D/stage263:$D/stage232:$D/stage226:$D/stage225:$D/stage179:$D/stage156:$D/stage330:$D/stage187:$D/stage90:$D:out/regional_pilot_20261028/shim:.
export PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore PYTHONDONTWRITEBYTECODE=1
JOBS=${JOBS:-16}
mkdir -p "$O/data" "$O/out" "$O/logs"
echo "$(date '+%F %T') test 1, step ${STEP:-none}, on $(hostname)"
no_ids() { # nothing that comes back may hold a subject ID
    if grep -rqaE '[0-9]{3}_S_[0-9]{3,5}' "$O/out" "$O/logs"; then stop "an output holds a subject ID"; fi
}
run() { # LOG COMMAND...: the output goes to the log, and a failure ends the job with the log's last line
    local log=$O/logs/$1
    shift
    "$@" > "$log" 2>&1 || stop "$(basename "$log"): $(tail -n 1 "$log" | sed -E 's/[0-9]{3}_S_[0-9]{3,5}/(a subject)/g' | cut -c1-300)"
}
python - <<'END' || stop "a module comes from another place"
import importlib

for m, d in {"graph322": "stage322", "graph320": "stage320", "score232": "stage232", "window330": "stage330", "new_labels": "stage187", "own_parts": "stage156"}.items():
    f = importlib.import_module(m).__file__
    assert f"/{d}/" in f, (m, f)
END
case "$STEP" in
checks)
    run people.log env OMP_NUM_THREADS="$JOBS" OPENBLAS_NUM_THREADS="$JOBS" MKL_NUM_THREADS="$JOBS" python "$S/load_real.py" people "$O/data" --adni "$A"
    cat "$O/logs/people.log"
    python "$S/region_adds.py" checks "$O/data" "$O/out" --jobs "$JOBS" > "$O/logs/checks.log" 2>&1 # it exits 1 if a check fails
    grep -q '^CHECKS ' "$O/logs/checks.log" || stop "checks.log: $(tail -n 1 "$O/logs/checks.log" | cut -c1-300)"
    cat "$O/logs/checks.log"
    ;;
score)
    [ "${APPROVED:-no}" = yes ] || stop "the real scores need their own go-ahead (APPROVED=yes)"
    grep -q '"passed": true' "$O/out/checks.json" 2> /dev/null || stop "the checks have not passed, so no real score is read"
    run scores.log python "$S/load_real.py" scores "$O/data" --adni "$A"
    run score.log python "$S/region_adds.py" score "$O/data" "$O/out" --jobs "$JOBS" --approved
    cat "$O/logs/score.log"
    ;;
*) stop "say checks or score" ;;
esac
no_ids
echo "$(date '+%F %T') TEST 1 $STEP DONE"
