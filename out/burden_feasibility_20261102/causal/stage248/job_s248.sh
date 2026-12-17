#!/bin/bash
# Stage 248 inside one CPU-only Run:ai job (rules in causal/stage248/NOTES.md, written 17 Dec 10:40 before any code or
# result). overlap248.py codes every training subject at 33 ADNI checkpoints (stage 220's CV seeds 42, 1, 2 at steps
# 2,000-20,000; stage 131's seeds 42, 1, 2 at step 20,000) under TailCode's stored BatchNorm gauge and under the gauge
# recomputed on the clean training images, finds each subject's 31 nearest as the code-batch rebuild does, and reads
# R248a and R248b after gates G1 (the training logs) and G2 (the exports; amendment A1). Each batch of images is read
# once and passed through every checkpoint. Nothing per subject leaves the cluster: only score.json, rules.txt and the
# log are meant to, each checked for a subject ID first. The job always exits 0; its last line says DONE or FAILED.
#   bash out/burden_feasibility_20261102/stage248/job_s248.sh
set -uo pipefail
cd "$(dirname "$0")/../../.."
D=out/burden_feasibility_20261102
A=$D/adni
O=$A/stage248
fail() { echo "$(date '+%F %T') stage 248 FAILED: $1"; exit 0; }
echo "$(date '+%F %T') stage 248 on $(hostname); $(nproc) CPUs visible"
export PYTHONPATH=$D/stage248:$D/stage220:$D/stage90:$D:out/regional_pilot_20261028/shim:.
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=32 OPENBLAS_NUM_THREADS=32 MKL_NUM_THREADS=32
[ -e "$O/score.json" ] && fail "adni/stage248/score.json already exists"
CV=()
C131=()
for s in 42 1 2; do
    run=adni_n4_96_codebatch_predict1_c20_20k_j3_v100_s$s
    for t in 02000 04000 06000 08000 10000 12000 14000 16000 18000 20000; do
        [ -s "$A/runs/$run/model_$t.pt" ] || fail "missing $A/runs/$run/model_$t.pt"
    done
    [ -s "$A/logs/$run.log" ] || fail "missing $A/logs/$run.log"
    [ -s "$A/stage220/exports/$run.npz" ] || fail "missing $A/stage220/exports/$run.npz"
    CV+=("$A/runs/$run")
    run=adni_n4_96_codebatch_predict1_c20_20k_j3_s$s
    [ -s "$A/runs/$run/model.pt" ] || fail "missing $A/runs/$run/model.pt"
    [ -s "$A/logs/$run.log" ] || fail "missing $A/logs/$run.log"
    [ -s "$A/stage131/exports/$run.npz" ] || fail "missing $A/stage131/exports/$run.npz"
    C131+=("$A/runs/$run")
done
for split in train val; do
    for k in t1 flair t1_res flair_res; do [ -s "$A/bank_n4_96/${split}_$k.npy" ] || fail "missing bank_n4_96/${split}_$k.npy"; done
done
mkdir -p "$O" || fail "cannot create $O"
python -c "import overlap248, warm, code_audit
assert '/stage248/' in overlap248.__file__, overlap248.__file__
assert warm.__file__.endswith('/stage220/warm.py'), warm.__file__
assert code_audit.warm is warm, code_audit.warm.__file__
import torch, sklearn; print('modules as expected; torch', torch.__version__, 'scikit-learn', sklearn.__version__)" \
    || fail "modules"

# --tf32-groups c131: stage 131 trained and exported on A100s, whose cuDNN convolutions run in TF32 by default, so its
# recomputed gauge statistics are described, not gated (amendment A1); stage 220's CV ran on V100s (no TF32)
python "$D/stage248/overlap248.py" measure "$O/score.json" --bank "$A/bank_n4_96" --logs "$A/logs" --threads 32 \
    --tf32-groups c131 \
    --group cv "$A/stage220/exports" 2000,4000,6000,8000,10000,12000,14000,16000,18000,20000 "${CV[@]}" \
    --group c131 "$A/stage131/exports" final "${C131[@]}"
status=$?
[ -s "$O/score.json" ] || fail "overlap248.py exited with status $status and wrote no score.json"
python "$D/stage248/overlap248.py" rules "$O/score.json" --summary "$O/rules.txt" > /dev/null || fail "rules"
for f in "$O/score.json" "$O/rules.txt"; do
    if grep -qE '[0-9]{3}_S_[0-9]{3,5}' "$f"; then fail "$f holds a subject ID"; fi
done
echo "$(date '+%F %T') stage 248 DONE"
exit 0
