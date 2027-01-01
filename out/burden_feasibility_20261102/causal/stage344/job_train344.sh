#!/bin/bash
# Stage 344 (rules: causal/stage344/NOTES.md) inside one Run:ai V100: one seed of Q, the matching 2 mm autoencoder. Stage 333's S job with one
# change, --recon-only (each scan's code must rebuild that scan, unmoved; the contrastive loss is logged and trains nothing).
#   bash out/burden_feasibility_20261102/stage344/job_train344.sh SEED
# Trains with stage 301's trainer through stage 333's whole333.py (saved every 1,000 steps: a pod that starts again goes on from there), checks
# the run against S's (run344.py), and exports its codes at its own best step, at S's and at step 20,000. Then the 1 mm autoencoder's (stage
# 313's P1) at step 20,000. Stage 333's job_train.sh, adapted. Always exits 0 (Run:ai would start the pod again); the last line says how it ended.
# S344_* shorten or redirect a trial on made-up scans; no job sets them.
set -uo pipefail
cd "$(dirname "$0")/../../.." || exit 0
D=out/burden_feasibility_20261102
A=${S344_ADNI:-$D/adni} BANK=${S344_BANK:-$D/adni/bank_n4_96}
STEPS=${S344_STEPS:-20000} EVERY=${S344_EVERY:-2000} SAVE=${S344_SAVE:-1000} REBUILD=${S344_REBUILD:-500}
PAUSE=${S344_PAUSE:-30}
H=$D/stage344 O=$A/stage344
SEED=${1:?usage: job_train344.sh SEED}
stop() { echo "$(date '+%F %T') JOB FAILED: $*"; exit 0; }
case "$SEED" in 42) BEST=14000 ;; 1) BEST=12000 ;; 2) BEST=6000 ;; *) stop "unsupported seed $SEED" ;; esac  # where S stops (stage 333)
BEST=${S344_BEST:-$BEST}
for pair in stage344/run344.py:b396634ab086 stage333/whole333.py:6d8974e37ec5 stage305/region305.py:502d51356a57 stage301/warm.py:74919e5963e4 \
    stage301/run_resumable.sh:66e1cef73170 stage301/resume301.py:da1d4f253b04 stage228/warm.py:9a37181e57fe stage228/export228.py:e39d2e2c8bc3 \
    stage276/warm.py:7722db0a2a5e stage276/export276.py:1e1537ea7743 stage90/adni_width.py:04369a9e05ec; do
    [ "$(sha256sum "$D/${pair%%:*}" 2> /dev/null | cut -c1-12)" = "${pair##*:}" ] || stop "${pair%%:*} is not ${pair##*:}"
done
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 PYTHONWARNINGS=ignore
SHIM=out/regional_pilot_20261028/shim:.
TRAIN_PATH=$D/stage301:$D/stage305:$D/stage90:$D:$SHIM
mkdir -p "$O"/{logs,ckpt,exports,curves} "$A"/{runs,logs,preempted}
S=adni_n4_96_codebatch_predict0_c512_20k_j1p5_aeenc_scanonly_s$SEED      # the contrastive partner (stage 333)
RUN=adni_n4_96_codebatch_predict0_c512_20k_j1p5_aerecon_scanonly_s$SEED
FINE=adni_n4_192_codebatch_predict0_c512_20k_j3_aerecon5_scanonly_s$SEED # the 1 mm autoencoder (stage 313)
FLAGS=(--pool tail --t1key t1 --real --rotate 3 --patch-weight 0 --contrastive-loss-type infonce --predict-weight 0 --content-units 512
    --code-batches "$REBUILD" --code-neighbours 31 --keep-checkpoints --backbone ae --cut-residual --seed "$SEED" --jitter 1.5 --recon-only)
gpu=$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>&1 | head -n 1)
echo "$(date '+%F %T') START stage 344, seed $SEED on $(hostname); gpu $gpu"
[ -e "$O/DONE_s$SEED" ] && { echo "$(date '+%F %T') JOB DONE seed $SEED (done before this start)"; exit 0; }

trained() { grep -qax DONE "$1" 2> /dev/null && [ -e "$2/report.json" ]; }
tries=0 status=0
until trained "$A/logs/$RUN.log" "$A/runs/$RUN"; do
    [ $tries -ge 2 ] && stop "seed $SEED: the trainer stopped twice (last status $status): $(tail -n 1 "$A/logs/$RUN.log" | cut -c1-160)"
    [ $tries -gt 0 ] && sleep "$PAUSE"
    tries=$((tries + 1))
    HEADER="$(date '+%F %T') $RUN on $(hostname) ($gpu): whole333.py train, stage301/warm.py $BANK cold $STEPS $EVERY ${FLAGS[*]} --resume-every $SAVE" \
        PYTHONPATH=$TRAIN_PATH PY=python \
        bash "$D/stage301/run_resumable.sh" "$A/logs/$RUN.log" "$A/runs/$RUN" "$A/preempted" -- \
        python "$D/stage333/whole333.py" train "$BANK" "$A/runs/$RUN" cold "$STEPS" "$EVERY" "${FLAGS[@]}" --resume-every "$SAVE"
    status=$?
done
for line in '^whole scans, .* shifts of up to 1.5 voxels' '^input: the scan alone' '^reconstruction only (stage 222 A'; do
    grep -qa "$line" "$A/logs/$RUN.log" || stop "seed $SEED: its log lacks: $line"
done
OWN=$(python "$H/run344.py" "$A/runs/$RUN/report.json" "$A/logs/$RUN.log" "$A/runs/$S/report.json" "$SEED" "$STEPS" "$EVERY" "$O/curves/s$SEED.json" 2>&1) \
    || stop "seed $SEED: $OWN"
echo "$(date '+%F %T') trained; its own best step $OWN, its partner's $BEST"

good_export() {  # FILE STEP: the file loads, holds 512 units a scan and records that step
    [ -f "$1" ] && PYTHONPATH='' python -c "import json, sys, numpy as np
d = np.load(sys.argv[1]); m = json.loads(str(d['meta']))
sys.exit(not (m['step'] == int(sys.argv[2]) and d['code_train'].shape[2] == 512 and np.isfinite(d['code_test']).all()))" "$1" "$2" 2> /dev/null
}
one_export() {  # RUN STEP CODE: CODE is the stage whose export reads this network
    local name file=model_$(printf %05d "$2").pt
    name=$1_step$(printf %05d "$2")
    good_export "$O/exports/$name.npz" "$2" && return 0
    rm -f "$O/exports/$name.npz"
    mkdir -p "$O/ckpt/$name"
    cp "$A/runs/$1/report.json" "$O/ckpt/$name/report.json"
    ln -sfn "$(realpath "$A/runs/$1")/$file" "$O/ckpt/$name/model.pt"
    PYTHONPATH=$D/stage$3:$D/stage90:$D:$SHIM python "$D/stage$3/export$3.py" "$O/exports" "$O/ckpt/$name" >> "$O/logs/export_s$SEED.log" 2>&1
    good_export "$O/exports/$name.npz" "$2" || stop "seed $SEED: no good export of $1 at step $2: $(tail -n 1 "$O/logs/export_s$SEED.log" | cut -c1-160)"
}
for step in $(printf '%s\n' "$OWN" "$BEST" "$STEPS" | sort -nu); do one_export "$RUN" "$step" 228; done
one_export "$FINE" "${S344_FINE_STEP:-20000}" 276
echo "$OWN $BEST" > "$O/DONE_s$SEED"
echo "$(date '+%F %T') JOB DONE seed $SEED"
