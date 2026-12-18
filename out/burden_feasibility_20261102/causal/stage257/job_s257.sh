#!/bin/bash
# Stage 257 inside a Run:ai job (rules in causal/stage257/NOTES.md). One of three parts:
#   a    CPU: V1 to V4 (score257.py codes), then V5 (score257.py fine)
#   net  GPU: stage 252's networks again, each box's components saved to adni/stage257/components (nets257.py)
#   b    CPU: V6 from those components (score257.py nets)
# The components are per person and stay on the cluster. Only the score_*.json, rules_*.txt and the logs are meant to
# leave, each checked for a subject ID first. The job always exits 0, so Run:ai never reruns it; its last line says DONE
# or FAILED.
#   bash out/burden_feasibility_20261102/stage257/job_s257.sh a|net|b
set -uo pipefail
PART=${1:?a, net or b}
cd "$(dirname "$0")/../../.."
D=out/burden_feasibility_20261102
A=$D/adni
O=$A/stage257
NETS=$D/stage252/networks
fail() { echo "$(date '+%F %T') stage 257 $PART FAILED: $1"; exit 0; }
echo "$(date '+%F %T') stage 257 $PART on $(hostname); $(nproc) CPUs visible"
P=""
for s in 257 254 252 247 245 243 241 235 234 225 223 221 218 214 213 212 190 179 156 90; do P=$P$D/stage$s:; done
export PYTHONPATH=$P$D:out/regional_pilot_20261028/shim:.
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p "$O" || fail "cannot make adni/stage257"
python -c "import core257, score257, nets257, core254, score252, nets252, score247, score245, score243, score241, noise241, \
    score235, core235, score234, score223, score218, score213, score212, score190, score179, region_adni as R, crop_gate
for m, k in ((core257, 257), (score257, 257), (nets257, 257), (core254, 254), (score252, 252), (nets252, 252),
             (score247, 247), (score245, 245), (score243, 243), (score241, 241), (noise241, 241), (score235, 235),
             (core235, 235), (score234, 234), (score223, 223), (score218, 218), (score213, 213), (score212, 212),
             (score190, 190), (score179, 179), (R, 156), (crop_gate, 156)):
    assert f'/stage{k}/' in m.__file__, (m.__name__, m.__file__)
assert R.COMPONENTS == score257.K64 == 64 and score247.WIDE == 128 and score257.STAGE == 257
import sklearn; print('modules as expected; scikit-learn', sklearn.__version__)" || fail "modules"
common=(--work "$A/stage156/work" --parcels "$A/stage212/parcels212.npz" --exports156 "$A/stage131/exports"
        --ae96 "$A/stage144/ae96/trained.npz" --ae96-untrained "$A/stage144/ae96/untrained.npz"
        --floors "$A/stage156/floors" --stage150 "$A/stage150" --manifest "$A/bank_n4_96/manifest.csv"
        --anchors "$A/stage105/anchors.csv" --freesurfer "$A/stage138/freesurfer.csv" --jobs 30)

score() {  # score PART_NAME options...: one report, never overwritten
    local name=$1; shift
    [ -e "$O/score_$name.json" ] && fail "adni/stage257/score_$name.json already exists"
    python "$D/stage257/score257.py" "$name" "$O/score_$name.json" "$@" "${common[@]}"
    local status=$?
    [ -s "$O/score_$name.json" ] || fail "score257.py $name exited with status $status and wrote no report"
    if [ "$status" != 0 ] && ! grep -q '"stopped"' "$O/score_$name.json"; then fail "score257.py $name exited with status $status"; fi
    grep -q '"stopped"' "$O/score_$name.json" && echo "$(date '+%F %T') stage 257 $name stops on a check"
    return 0
}
closing() {  # closing RULES_NAME report...: the rules text, and the ID check on everything meant to leave
    local text=$1; shift
    python "$D/stage257/score257.py" rules "$@" --summary "$O/$text" > /dev/null || fail "rules"
    for f in "$@" "$O/$text"; do
        if grep -qE '[0-9]{3}_S_[0-9]{3,5}' "$f"; then fail "$f holds a subject ID"; fi
    done
}

case "$PART" in
a)
    for f in "$A/stage235/score.json" "$A/stage241/score.json" "$A/stage247/score.json" "$A/bank_n4_96_coreg/bank_meta.json" \
             "$A/bank_n4_192/bank_meta.json" "$A"/stage218/exports/s{42,1,2}_160k.npz; do
        [ -s "$f" ] || fail "missing $f"
    done
    score codes --bank "$A/bank_n4_96" --new-bank "$A/bank_n4_96_coreg" --exports160k "$A/stage218/exports" \
        --cached235 "$A/stage235/score.json" --cached241 "$A/stage241/score.json"
    score fine --bank "$A/bank_n4_96" --bank1 "$A/bank_n4_192" --cached247 "$A/stage247/score.json"
    closing rules_a.txt "$O/score_codes.json" "$O/score_fine.json"
    ;;
net)
    nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
    python -c "import torch; assert torch.cuda.is_available(), 'no GPU'; print('torch', torch.__version__)" || fail "no GPU"
    [ -e "$O/components" ] && fail "adni/stage257/components already exists"
    for f in "$A/stage252/score.json" "$NETS/parity252.json" "$NETS"/{anatomix,anatomix_twin,mae,simclr,resenc_twin}.pt; do
        [ -s "$f" ] || fail "missing $f"
    done
    python "$D/stage257/nets257.py" "$O/components" --bank "$A/bank_n4_96" --bank1 "$A/bank_n4_192" --nets "$NETS" \
        --parcels "$A/stage212/parcels212.npz" --cached252 "$A/stage252/score.json" --jobs 8 || fail "nets257.py"
    grep -q '"done": true' "$O/components/components257.json" || fail "the components are not finished"
    if grep -qE '[0-9]{3}_S_[0-9]{3,5}' "$O/components/components257.json"; then fail "components257.json holds a subject ID"; fi
    du -sh "$O/components"
    ;;
b)
    grep -q '"done": true' "$O/components/components257.json" 2> /dev/null || fail "the network job has not finished"
    score nets --bank "$A/bank_n4_96" --components "$O/components" --cached252 "$A/stage252/score.json"
    closing rules_b.txt "$O/score_nets.json"
    ;;
*) fail "no part $PART" ;;
esac
echo "$(date '+%F %T') stage 257 $PART DONE"
exit 0
