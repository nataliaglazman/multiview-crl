#!/bin/bash
# Stage 313, the contrastive model at a narrower code (rules in causal/stage313/NOTES.md, written 22 Dec 12:21, before any
# of its code or runs): stage 276's R1 job with one change, --content-units WIDTH in place of 512. Trains with stage 276's
# trainer (stage276/warm.py, unchanged) and --resume, so a run that Run:ai restarts continues after its last checkpoint;
# then picks the checkpoint by stage 267's rule (stop313.py) and exports it with stage 276's export276.py. In Run:ai:
#   bash out/burden_feasibility_20261102/stage313/job_width.sh WIDTH SEED      (WIDTH 256, 128 or 64; SEED 42, 1 or 2)
# Stage 276's job_train.sh, adapted. S313_LAST, S313_EVERY, S313_CELLS and S313_DEVICE are for the trial on made-up scans.
set -euo pipefail
cd "$(dirname "$0")/../../.."
D=out/burden_feasibility_20261102
A=$D/adni
O=$A/stage313
WIDTH=${1:?usage: job_width.sh WIDTH SEED}
SEED=${2:?usage: job_width.sh WIDTH SEED}
case " 256 128 64 " in *" $WIDTH "*) ;; *) echo "REFUSED: unsupported width: $WIDTH"; exit 2 ;; esac
case " 42 1 2 " in *" $SEED "*) ;; *) echo "REFUSED: unsupported seed: $SEED"; exit 2 ;; esac
LAST=${S313_LAST:-20000}
EVERY=${S313_EVERY:-2000}
CELLS=${S313_CELLS:-6}
BANK=$A/bank_n4_192
RUN=adni_n4_192_codebatch_predict0_c${WIDTH}_20k_j3_aeenc5_scanonly_s$SEED
TAG=R${WIDTH}_s$SEED
check() { # FILE SHA
    [ "$(sha256sum "$1" | cut -c1-12)" = "$2" ] || { echo "REFUSED: $1 is not the checked $2"; exit 2; }
}
check $D/stage276/warm.py 7722db0a2a5e
check $D/stage276/export276.py 1e1537ea7743
check $D/stage90/adni_width.py 04369a9e05ec
check $D/stage313/stop313.py 490fb94a02f9
# Stage 276's COMMON and R1's EXTRA, with the width changed.
FLAGS=(--pool tail --t1key t1 --real --jitter 3 --rotate 3 --patch-weight 0 --contrastive-loss-type infonce
    --predict-weight 0 --content-units "$WIDTH" --code-batches 500 --code-neighbours 31 --keep-checkpoints --backbone ae
    --cut-residual --resume --fifth-conv --seed "$SEED")
if [ -n "${S313_DEVICE:-}" ]; then FLAGS+=(--device "$S313_DEVICE"); fi
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 THREADS=8
export PYTHONPATH=$D/stage276:$D/stage90:$D:out/regional_pilot_20261028/shim:.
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
        echo "$(date '+%F %T') stage276/warm.py $BANK cold $LAST $EVERY ${FLAGS[*]}" > "$LOG"
    fi
    python "$D/stage276/warm.py" "$BANK" "$A/runs/$RUN" cold "$LAST" "$EVERY" "${FLAGS[@]}" >> "$LOG" 2>&1
    grep -q '^DONE' "$LOG" || { echo "$RUN did not finish training"; exit 1; }
fi
for line in "fifth convolution: the map is $CELLS^3 cells" "input: the scan alone" \
    "backbone: stage 157's autoencoder encoder per view, edge $(( CELLS * 32 )) code units $WIDTH"; do
    grep -qF "$line" "$LOG" || { echo "$RUN: the log lacks: $line"; exit 1; }
done
STEP=$(python "$D/stage313/stop313.py" "$A/runs/$RUN/report.json" contrastive "$LAST" "$EVERY")
NAME=${RUN}_step$STEP
mkdir -p "$O/ckpt/$NAME"
cp "$A/runs/$RUN/report.json" "$O/ckpt/$NAME/report.json"
ln -sfn "$PWD/$A/runs/$RUN/model_$(printf %05d "$STEP").pt" "$O/ckpt/$NAME/model.pt"
rm -f "$O/exports/$NAME.npz"  # only this run's own export, half-written if a restart cut it
python "$D/stage276/export276.py" "$O/exports" "$O/ckpt/$NAME" >> "$O/logs/export_$TAG.log" 2>&1
python - "$O/exports/$NAME.npz" "$STEP" "$WIDTH" <<'PY'
import json, sys
import numpy as np
d = np.load(sys.argv[1])
shape = d["code_train"].shape
assert json.loads(str(d["meta"]))["step"] == int(sys.argv[2]), "the export records another step"
assert shape[-1] == int(sys.argv[3]) and np.isfinite(d["code_train"]).all(), shape
PY
echo "$STEP" > "$O/stops/$TAG.txt"
echo DONE > "$O/DONE_$TAG"
echo "$(date '+%F %T') $TAG DONE, read at step $STEP"
