#!/bin/bash
# Stage 258 inside one CPU-only Run:ai job (rules in causal/stage258/NOTES.md, written 17 Dec 22:30 before any code or
# result). swap258.py codes every training subject at stage 248's 33 ADNI checkpoints (stage 220's CV seeds 42, 1, 2 at
# 2,000-20,000; stage 131's seeds 42, 1, 2 at step 20,000) under the stored and the recomputed gauge, as stage 248 did,
# and reads where the swapped-in neighbours sat (R258) after gate G0 (stage 248's figures reproduced from its
# score.json). Groups, runs and steps come in stage 248's order, so the gauge-noise resamples are stage 248's. Only
# training images are read. Nothing per subject leaves the cluster: only score.json, rules.txt and the log are meant
# to, each checked for a subject ID first. The job always exits 0; its last line says DONE or FAILED.
#   bash out/burden_feasibility_20261102/stage258/job_s258.sh
set -uo pipefail
cd "$(dirname "$0")/../../.."
D=out/burden_feasibility_20261102
A=$D/adni
O=$A/stage258
fail() { echo "$(date '+%F %T') stage 258 FAILED: $1"; exit 0; }
echo "$(date '+%F %T') stage 258 on $(hostname); $(nproc) CPUs visible"
export PYTHONPATH=$D/stage258:$D/stage248:$D/stage220:$D/stage90:$D:out/regional_pilot_20261028/shim:.
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=32 OPENBLAS_NUM_THREADS=32 MKL_NUM_THREADS=32
[ -e "$O/score.json" ] && fail "adni/stage258/score.json already exists"
[ -s "$A/stage248/score.json" ] || fail "missing adni/stage248/score.json (gate G0's anchor)"
CV=()
C131=()
for s in 42 1 2; do
    run=adni_n4_96_codebatch_predict1_c20_20k_j3_v100_s$s
    for t in 02000 04000 06000 08000 10000 12000 14000 16000 18000 20000; do
        [ -s "$A/runs/$run/model_$t.pt" ] || fail "missing $A/runs/$run/model_$t.pt"
    done
    CV+=("$A/runs/$run")
    run=adni_n4_96_codebatch_predict1_c20_20k_j3_s$s
    [ -s "$A/runs/$run/model.pt" ] || fail "missing $A/runs/$run/model.pt"
    C131+=("$A/runs/$run")
done
for k in t1 flair t1_res flair_res; do [ -s "$A/bank_n4_96/train_$k.npy" ] || fail "missing bank_n4_96/train_$k.npy"; done
mkdir -p "$O" || fail "cannot create $O"
python -c "import swap258, overlap248, warm, code_audit
assert '/stage258/' in swap258.__file__, swap258.__file__
assert '/stage248/' in overlap248.__file__, overlap248.__file__
assert warm.__file__.endswith('/stage220/warm.py'), warm.__file__
assert code_audit.warm is warm, code_audit.warm.__file__
import torch, sklearn; print('modules as expected; torch', torch.__version__, 'scikit-learn', sklearn.__version__)" \
    || fail "modules"
python "$D/stage258/swap258.py" measure "$O/score.json" --bank "$A/bank_n4_96" --anchor "$A/stage248/score.json" \
    --threads 32 \
    --group cv 2000,4000,6000,8000,10000,12000,14000,16000,18000,20000 "${CV[@]}" \
    --group c131 final "${C131[@]}"
status=$?
[ -s "$O/score.json" ] || fail "swap258.py exited with status $status and wrote no score.json"
python "$D/stage258/swap258.py" rules "$O/score.json" --summary "$O/rules.txt" > /dev/null || fail "rules"
for f in "$O/score.json" "$O/rules.txt"; do
    if grep -qE '[0-9]{3}_S_[0-9]{3,5}' "$f"; then fail "$f holds a subject ID"; fi
done
echo "$(date '+%F %T') stage 258 DONE"
exit 0
