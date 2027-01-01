#!/bin/bash
# Stage 315, P256, P128 and P64: the matching 1 mm autoencoders at narrower codes (rules in causal/stage315/NOTES.md, written
# before this code or any run): stage 313's P1 job (job_rebuild.sh) with one change, --content-units. The trainer is stage
# 313's copy, unchanged. Exports two checkpoints: the run's own stopping point (stage 267's rule on its held-out rebuilding
# loss) and the step at which its contrastive twin (stage 313's R256, R128 or R64, same seed) stops. In Run:ai:
#   bash out/burden_feasibility_20261102/stage315/job_ae.sh UNITS SEED      (UNITS 256, 128 or 64; SEED 42, 1 or 2)
# S315_LAST, S315_EVERY, S315_CELLS and S315_DEVICE are for the trial on made-up scans.
set -euo pipefail
cd "$(dirname "$0")/../../.."
D=out/burden_feasibility_20261102
A=$D/adni
O=$A/stage315
UNITS=${1:?usage: job_ae.sh UNITS SEED}
SEED=${2:?usage: job_ae.sh UNITS SEED}
case "$UNITS" in 256|128|64) ;; *) echo "REFUSED: unsupported width: $UNITS"; exit 2 ;; esac
case "$SEED" in 42|1|2) ;; *) echo "REFUSED: unsupported seed: $SEED"; exit 2 ;; esac
TWINFILE=$A/stage313/stops/R${UNITS}_s$SEED.txt   # written by the contrastive twin's own job when it is done
LAST=${S315_LAST:-20000}
EVERY=${S315_EVERY:-2000}
CELLS=${S315_CELLS:-6}
BANK=$A/bank_n4_192
RUN=adni_n4_192_codebatch_predict0_c${UNITS}_20k_j3_aerecon5_scanonly_s$SEED
TAG=P${UNITS}_s$SEED
check() { # FILE SHA
    [ "$(sha256sum "$1" | cut -c1-12)" = "$2" ] || { echo "REFUSED: $1 is not the checked $2"; exit 2; }
}
check $D/stage313/warm.py dce3bcec9fd4
check $D/stage276/warm.py 7722db0a2a5e
check $D/stage276/export276.py 1e1537ea7743
check $D/stage90/adni_width.py 04369a9e05ec
check $D/stage313/stop313.py 490fb94a02f9
# The contrastive twin's flags (stage 313's job_width.sh), then the changed loss and the memory option.
FLAGS=(--pool tail --t1key t1 --real --jitter 3 --rotate 3 --patch-weight 0 --contrastive-loss-type infonce
    --predict-weight 0 --content-units "$UNITS" --code-batches 500 --code-neighbours 31 --keep-checkpoints --backbone ae
    --cut-residual --resume --fifth-conv --seed "$SEED" --recon-only --one-scan-type-at-a-time)
if [ -n "${S315_DEVICE:-}" ]; then FLAGS+=(--device "$S315_DEVICE"); fi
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
    "backbone: stage 157's autoencoder encoder per view, edge $(( CELLS * 32 )) code units $UNITS" "one scan type at a time"; do
    grep -qF "$line" "$LOG" || { echo "$RUN: the log lacks: $line"; exit 1; }
done
if grep -q '^resumed after step' "$LOG"; then
    [ "$(grep -c '^resumed after step' "$LOG")" = "$(grep -c '^resumed the decoders too' "$LOG")" ] \
        || { echo "$RUN: a restart did not bring the decoders back"; exit 1; }
fi
STEP=$(python "$D/stage313/stop313.py" "$A/runs/$RUN/report.json" rebuild "$LAST" "$EVERY")
for _ in $(seq 1 180); do [ -s "$TWINFILE" ] && break; sleep "${S315_NAP:-60}"; done
[ -s "$TWINFILE" ] || { echo "$RUN: its contrastive twin has no stopping point yet ($TWINFILE)"; exit 1; }
TWIN=$(cat "$TWINFILE")
[[ "$TWIN" =~ ^[0-9]+$ ]] || { echo "$RUN: not a step: $TWIN"; exit 1; }
export PYTHONPATH=$D/stage276:$REST
for step in $(printf '%s\n' "$STEP" "$TWIN" | sort -un); do
    NAME=${RUN}_step$step
    mkdir -p "$O/ckpt/$NAME"
    cp "$A/runs/$RUN/report.json" "$O/ckpt/$NAME/report.json"
    ln -sfn "$PWD/$A/runs/$RUN/model_$(printf %05d "$step").pt" "$O/ckpt/$NAME/model.pt"
    rm -f "$O/exports/$NAME.npz"  # only this run's own export, half-written if a restart cut it
    python "$D/stage276/export276.py" "$O/exports" "$O/ckpt/$NAME" >> "$O/logs/export_$TAG.log" 2>&1
    python - "$O/exports/$NAME.npz" "$step" "$UNITS" <<'PY'
import json, sys
import numpy as np
d = np.load(sys.argv[1])
assert json.loads(str(d["meta"]))["step"] == int(sys.argv[2]), "the export records another step"
assert d["code_train"].shape[-1] == int(sys.argv[3]) and np.isfinite(d["code_train"]).all(), d["code_train"].shape
PY
done
echo "$STEP $TWIN" > "$O/stops/$TAG.txt"
echo DONE > "$O/DONE_$TAG"
echo "$(date '+%F %T') $TAG DONE, read at step $STEP (its own) and $TWIN (its contrastive twin's)"
