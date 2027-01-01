#!/bin/bash
# Stage 313, P1: the matching 1 mm autoencoder (rules in causal/stage313/NOTES.md, written 22 Dec 12:21, before any of its
# code or runs): stage 276's R1 job with one change, --recon-only (each scan's code must rebuild that scan, unmoved, through
# stage 157's 1 mm decoder; the contrastive loss is logged and trains nothing). Trains with this stage's copy of the trainer
# (warm.py; check_copy313.txt), which keeps the decoders in resume.pt and takes the two scan types one after the other.
# Then exports two checkpoints with stage 276's export276.py: P1's own stopping point (stage 267's rule on its held-out
# rebuilding loss) and R1's step for the same seed. In Run:ai:
#   bash out/burden_feasibility_20261102/stage313/job_rebuild.sh SEED      (SEED 42, 1 or 2)
# job_width.sh, adapted. S313_LAST, S313_EVERY, S313_CELLS, S313_TWIN and S313_DEVICE are for the trial on made-up scans.
set -euo pipefail
cd "$(dirname "$0")/../../.."
D=out/burden_feasibility_20261102
A=$D/adni
O=$A/stage313
SEED=${1:?usage: job_rebuild.sh SEED}
case "$SEED" in 42) TWIN=16000 ;; 1) TWIN=10000 ;; 2) TWIN=12000 ;; *) echo "REFUSED: unsupported seed: $SEED"; exit 2 ;; esac
TWIN=${S313_TWIN:-$TWIN}   # R1's stopping points (stage 290)
LAST=${S313_LAST:-20000}
EVERY=${S313_EVERY:-2000}
CELLS=${S313_CELLS:-6}
BANK=$A/bank_n4_192
RUN=adni_n4_192_codebatch_predict0_c512_20k_j3_aerecon5_scanonly_s$SEED
TAG=P1_s$SEED
check() { # FILE SHA
    [ "$(sha256sum "$1" | cut -c1-12)" = "$2" ] || { echo "REFUSED: $1 is not the checked $2"; exit 2; }
}
check $D/stage313/warm.py dce3bcec9fd4
check $D/stage276/warm.py 7722db0a2a5e
check $D/stage276/export276.py 1e1537ea7743
check $D/stage90/adni_width.py 04369a9e05ec
check $D/stage313/stop313.py 490fb94a02f9
# R1's flags (stage 276's COMMON and R1's EXTRA), then the one change and the memory option.
FLAGS=(--pool tail --t1key t1 --real --jitter 3 --rotate 3 --patch-weight 0 --contrastive-loss-type infonce
    --predict-weight 0 --content-units 512 --code-batches 500 --code-neighbours 31 --keep-checkpoints --backbone ae
    --cut-residual --resume --fifth-conv --seed "$SEED" --recon-only --one-scan-type-at-a-time)
if [ -n "${S313_DEVICE:-}" ]; then FLAGS+=(--device "$S313_DEVICE"); fi
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 THREADS=8
REST=$D/stage90:$D:out/regional_pilot_20261028/shim:.
mkdir -p "$O/logs" "$O/exports" "$O/ckpt" "$O/stops" "$A/runs" "$A/logs"
LOG=$A/logs/$RUN.log
if [ -e "$O/DONE_$TAG" ]; then echo "$RUN is already done"; exit 0; fi
echo "$(date '+%F %T') $TAG on $(hostname): $RUN; gpu $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>&1 | head -n 1)"
if [ -e "$LOG" ] && grep -q '^DONE' "$LOG"; then
    echo "$RUN finished training earlier; exporting"
else
    # A run restarted before its first checkpoint has a folder and no resume.pt: move it aside and start again.
    if [ -e "$A/runs/$RUN" ] && [ ! -e "$A/runs/$RUN/resume.pt" ]; then
        P=$A/preempted/${RUN}_$(date +%m%d_%H%M%S)
        mkdir -p "$P"
        mv "$A/runs/$RUN" "$P/"
        if [ -e "$LOG" ]; then mv "$LOG" "$P/"; fi
        echo "$(date '+%F %T') $RUN had no checkpoint yet: moved to $P; training from step 0"
    fi
    if [ -e "$A/runs/$RUN/resume.pt" ]; then
        echo "$(date '+%F %T') resuming $RUN after its last checkpoint" | tee -a "$LOG"
    else
        echo "$(date '+%F %T') stage313/warm.py $BANK cold $LAST $EVERY ${FLAGS[*]}" > "$LOG"
    fi
    PYTHONPATH=$D/stage313:$REST python "$D/stage313/warm.py" "$BANK" "$A/runs/$RUN" cold "$LAST" "$EVERY" "${FLAGS[@]}" \
        >> "$LOG" 2>&1
    grep -q '^DONE' "$LOG" || { echo "$RUN did not finish training"; exit 1; }
fi
for line in "fifth convolution: the map is $CELLS^3 cells" "input: the scan alone" "reconstruction only (stage 222 A" \
    "backbone: stage 157's autoencoder encoder per view, edge $(( CELLS * 32 )) code units 512" "one scan type at a time"; do
    grep -qF "$line" "$LOG" || { echo "$RUN: the log lacks: $line"; exit 1; }
done
if grep -q '^resumed after step' "$LOG"; then
    [ "$(grep -c '^resumed after step' "$LOG")" = "$(grep -c '^resumed the decoders too' "$LOG")" ] \
        || { echo "$RUN: a restart did not bring the decoders back"; exit 1; }
fi
STEP=$(python "$D/stage313/stop313.py" "$A/runs/$RUN/report.json" rebuild "$LAST" "$EVERY")
export PYTHONPATH=$D/stage276:$REST
for step in $(printf '%s\n' "$STEP" "$TWIN" | sort -un); do
    NAME=${RUN}_step$step
    mkdir -p "$O/ckpt/$NAME"
    cp "$A/runs/$RUN/report.json" "$O/ckpt/$NAME/report.json"
    ln -sfn "$PWD/$A/runs/$RUN/model_$(printf %05d "$step").pt" "$O/ckpt/$NAME/model.pt"
    rm -f "$O/exports/$NAME.npz"  # only this run's own export, half-written if a restart cut it
    python "$D/stage276/export276.py" "$O/exports" "$O/ckpt/$NAME" >> "$O/logs/export_$TAG.log" 2>&1
    python - "$O/exports/$NAME.npz" "$step" <<'PY'
import json, sys
import numpy as np
d = np.load(sys.argv[1])
assert json.loads(str(d["meta"]))["step"] == int(sys.argv[2]), "the export records another step"
assert d["code_train"].shape[-1] == 512 and np.isfinite(d["code_train"]).all(), d["code_train"].shape
PY
done
echo "$STEP $TWIN" > "$O/stops/$TAG.txt"
echo DONE > "$O/DONE_$TAG"
echo "$(date '+%F %T') $TAG DONE, read at step $STEP (its own) and $TWIN (R1's)"
