#!/bin/bash
# Stage 257 again under amendment A4, inside a Run:ai job (rules and A4 in causal/stage257/NOTES.md). The first run's V5
# and V6 parts stopped on gate G2 with no reads. Each runs again here, alone, on stage257/a4/'s code (the amended check):
#   c    CPU: V5 (score257.py fine)
#   d    CPU: V6 (score257.py nets), from the components the 18 Dec network job saved in adni/stage257/components
# Reports go to adni/stage257/a4/. The first run's code, reports and components are read or left alone, never written.
# Only the score_*.json, rules_*.txt and the logs are meant to leave, each checked for a subject ID first. The job always
# exits 0, so Run:ai never reruns it; its last line says DONE or FAILED.
#   bash out/burden_feasibility_20261102/stage257/a4/job_s257_a4.sh c|d
set -uo pipefail
PART=${1:?c or d}
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
A=$D/adni
C=$D/stage257/a4
O=$A/stage257/a4
fail() { echo "$(date '+%F %T') stage 257 $PART FAILED: $1"; exit 0; }
echo "$(date '+%F %T') stage 257 $PART (amendment A4) on $(hostname); $(nproc) CPUs visible"
P=$C:
for s in 254 252 247 245 243 241 235 234 225 223 221 218 214 213 212 190 179 156 90; do P=$P$D/stage$s:; done
export PYTHONPATH=$P$D:out/regional_pilot_20261028/shim:.
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p "$O" || fail "cannot make adni/stage257/a4"
python -c "import core257, score257, core254, score252, score247, score245, score243, score241, noise241, \
    score235, core235, score234, score223, score218, score213, score212, score190, score179, region_adni as R, crop_gate
for m, k in ((core257, '257/a4'), (score257, '257/a4'), (core254, 254), (score252, 252),
             (score247, 247), (score245, 245), (score243, 243), (score241, 241), (noise241, 241), (score235, 235),
             (core235, 235), (score234, 234), (score223, 223), (score218, 218), (score213, 213), (score212, 212),
             (score190, 190), (score179, 179), (R, 156), (crop_gate, 156)):
    assert f'/stage{k}/' in m.__file__, (m.__name__, m.__file__)
assert R.COMPONENTS == score257.K64 == 64 and score247.WIDE == 128 and score257.STAGE == 257
assert 'amendment' in core257.held_to_old.__doc__ and hasattr(score257.Job, 'gate'), 'not the amended code'
import sklearn; print('modules as expected; scikit-learn', sklearn.__version__)" || fail "modules"
common=(--work "$A/stage156/work" --parcels "$A/stage212/parcels212.npz" --exports156 "$A/stage131/exports"
        --ae96 "$A/stage144/ae96/trained.npz" --ae96-untrained "$A/stage144/ae96/untrained.npz"
        --floors "$A/stage156/floors" --stage150 "$A/stage150" --manifest "$A/bank_n4_96/manifest.csv"
        --anchors "$A/stage105/anchors.csv" --freesurfer "$A/stage138/freesurfer.csv" --jobs 30)

score() {  # score PART_NAME options...: one report, never overwritten
    local name=$1; shift
    [ -e "$O/score_$name.json" ] && fail "adni/stage257/a4/score_$name.json already exists"
    python "$C/score257.py" "$name" "$O/score_$name.json" "$@" "${common[@]}"
    local status=$?
    [ -s "$O/score_$name.json" ] || fail "score257.py $name exited with status $status and wrote no report"
    if [ "$status" != 0 ] && ! grep -q '"stopped"' "$O/score_$name.json"; then fail "score257.py $name exited with status $status"; fi
    grep -q '"stopped"' "$O/score_$name.json" && echo "$(date '+%F %T') stage 257 $name stops on a check"
    return 0
}
closing() {  # closing RULES_NAME report...: the rules text, and the ID check on everything meant to leave
    local text=$1; shift
    python "$C/score257.py" rules "$@" --summary "$O/$text" > /dev/null || fail "rules"
    for f in "$@" "$O/$text"; do
        if grep -qE '[0-9]{3}_S_[0-9]{3,5}' "$f"; then fail "$f holds a subject ID"; fi
    done
}

case "$PART" in
c)
    for f in "$A/stage247/score.json" "$A/bank_n4_96/bank_meta.json" "$A/bank_n4_192/bank_meta.json"; do
        [ -s "$f" ] || fail "missing $f"
    done
    score fine --bank "$A/bank_n4_96" --bank1 "$A/bank_n4_192" --cached247 "$A/stage247/score.json"
    closing rules_c.txt "$O/score_fine.json"
    ;;
d)
    grep -q '"done": true' "$A/stage257/components/components257.json" 2> /dev/null || fail "the network job's components are not there"
    score nets --bank "$A/bank_n4_96" --components "$A/stage257/components" --cached252 "$A/stage252/score.json"
    closing rules_d.txt "$O/score_nets.json"
    ;;
*) fail "no part $PART" ;;
esac
echo "$(date '+%F %T') stage 257 $PART DONE"
exit 0
