#!/bin/bash
# Stage 405 inside one Run:ai V100 (rules: causal/stage405/RULES.md): the 1 mm whole-brain network with the finer last layer (12^3 x 8 in place of 6^3 x 64), seed 42. Written by make_jobs405.py.
#   bash out/burden_feasibility_20261102/stage405/job_train405.sh F|G
# F: stage 276's R1 command (contrastive) with --fine-last. G: stage 313's P1 command (F's plus --recon-only, the two scan types in turn) with --fine-last.
# Trains with this stage's trainer copy (warm.py; check_copy405.txt) with --resume: a pod that Run:ai moves goes on after its last save. Then exports the codes with export405.py: F at its stopping
# point (lowest held-out matching loss, the earlier on a tie) and at step 20,000; G at the same steps if F has ended by then, otherwise at every kept step, so that it never waits for F.
# Always exits 0 (a non-zero exit makes Run:ai start the pod again); the last line says how it ended. S405_* shorten or redirect a rehearsal on made-up scans; no job sets them.
set -uo pipefail
cd "$(dirname "$0")/../../.." || exit 0
D=out/burden_feasibility_20261102
A=${S405_ADNI:-$D/adni} BANK=${S405_BANK:-$D/adni/bank_n4_192}
STEPS=${S405_STEPS:-20000} EVERY=${S405_EVERY:-2000} CELLS=${S405_CELLS:-12} REBUILD=${S405_REBUILD:-500}
H=$D/stage405 O=$A/stage405 SEED=42
ARM=${1:?usage: job_train405.sh F|G}
stop() { echo "$(date '+%F %T') JOB FAILED: $*"; exit 0; }
case "$ARM" in F) KIND=aeenc5fine MORE=() ;; G) KIND=aerecon5fine MORE=(--recon-only --one-scan-type-at-a-time) ;; *) stop "unsupported arm $ARM" ;; esac
for pair in stage405/RULES.md:801bf3763585 stage405/warm.py:a0093d319a74 stage405/export405.py:7cd294401164 stage90/adni_width.py:04369a9e05ec; do
    [ "$(sha256sum "$D/${pair%%:*}" 2> /dev/null | cut -c1-12)" = "${pair##*:}" ] || stop "${pair%%:*} is not ${pair##*:}"
done
# R1's flags (stage 276's COMMON and R1's EXTRA), the new option, and for G stage 313's two
FLAGS=(--pool tail --t1key t1 --real --jitter 3 --rotate 3 --patch-weight 0 --contrastive-loss-type infonce
    --predict-weight 0 --content-units 512 --code-batches "$REBUILD" --code-neighbours 31 --keep-checkpoints --backbone ae
    --cut-residual --resume --fifth-conv --seed "$SEED" --fine-last "${MORE[@]}")
[ -z "${S405_DEVICE:-}" ] || FLAGS+=(--device "$S405_DEVICE")
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 THREADS=8 PYTHONWARNINGS=ignore
export PYTHONPATH=$H:$D/stage90:$D:out/regional_pilot_20261028/shim:.
RUN=adni_n4_192_codebatch_predict0_c512_20k_j3_${KIND}_scanonly_s$SEED
LOG=$O/logs/$RUN.log
mkdir -p "$O"/{logs,exports,ckpt,runs,preempted} || stop "no folder"
echo "$(date '+%F %T') START stage 405, arm $ARM, seed $SEED on $(hostname); gpu $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>&1 | head -n 1)"
[ -e "$O/DONE_$ARM" ] && { echo "$(date '+%F %T') JOB DONE arm $ARM (done before this start)"; exit 0; }
tries=0
until grep -qa '^DONE' "$LOG" 2> /dev/null && [ -e "$O/runs/$RUN/report.json" ]; do
    [ $tries -ge 2 ] && stop "arm $ARM: the trainer stopped twice: $(tail -n 1 "$LOG" | cut -c1-200)"
    tries=$((tries + 1))
    if [ -e "$O/runs/$RUN" ] && [ ! -e "$O/runs/$RUN/resume.pt" ]; then  # stopped before its first save: start again
        P=$O/preempted/${RUN}_$(date +%m%d_%H%M%S); mkdir -p "$P"; mv "$O/runs/$RUN" "$P/"; [ -e "$LOG" ] && mv "$LOG" "$P/"
    fi
    echo "$(date '+%F %T') $RUN on $(hostname): stage405/warm.py $BANK cold $STEPS $EVERY ${FLAGS[*]}; $([ -e "$O/runs/$RUN/resume.pt" ] && echo "continues after its last save" || echo "from step 0")" >> "$LOG"
    python "$H/warm.py" "$BANK" "$O/runs/$RUN" cold "$STEPS" "$EVERY" "${FLAGS[@]}" >> "$LOG" 2>&1
done
lines=("fine last layer: the map is $CELLS^3 cells of 8 channels" "input: the scan alone" "backbone: stage 157's autoencoder encoder per view, edge $((CELLS * 16)) code units 512")
[ "$ARM" = F ] || lines+=("reconstruction only (stage 222 A" "one scan type at a time")
for line in "${lines[@]}"; do grep -qaF "$line" "$LOG" || stop "arm $ARM: the log lacks: $line"; done
grep -qaF "fifth convolution: the map" "$LOG" && stop "arm $ARM: the log names the old fifth convolution"
if [ "$ARM" = G ] && grep -qa '^resumed after step' "$LOG"; then
    [ "$(grep -ac '^resumed after step' "$LOG")" = "$(grep -ac '^resumed the decoders too' "$LOG")" ] || stop "arm $ARM: a restart did not bring the decoders back"
fi
[ "$(ls "$O/runs/$RUN"/model_*.pt 2> /dev/null | wc -l)" -ge $((STEPS / EVERY)) ] || stop "arm $ARM: kept checkpoints are missing"
if [ "$ARM" = F ]; then
    at=$(PYTHONPATH='' python -c "import json, math, sys
h = json.load(open(sys.argv[1]))['history']; steps, every = int(sys.argv[2]), int(sys.argv[3])
assert [r['step'] for r in h] == list(range(0, steps + 1, every)) and all(math.isfinite(r['heldout']['heldout_loss']) for r in h)
print(min((r['heldout']['heldout_loss'], r['step']) for r in h if r['step'] > 0)[1])" "$O/runs/$RUN/report.json" "$STEPS" "$EVERY" 2> /dev/null) || stop "arm F: no complete validation curve"
    reads="$at $STEPS"
elif [ -s "$O/DONE_F" ]; then reads="$(cat "$O/DONE_F") $STEPS"
else reads=$(seq -s ' ' "$EVERY" "$EVERY" "$STEPS")
fi
good_export() {  # FILE STEP: the file loads, holds 512 numbers a scan and records that step
    [ -f "$1" ] && PYTHONPATH='' python -c "import json, sys, numpy as np
d = np.load(sys.argv[1]); m = json.loads(str(d['meta']))
sys.exit(not (m['step'] == int(sys.argv[2]) and d['code_train'].shape[2] == 512 and np.isfinite(d['code_test']).all()))" "$1" "$2" 2> /dev/null
}
for step in $(printf '%s\n' $reads | sort -nu); do
    name=${RUN}_step$(printf %05d "$step")
    good_export "$O/exports/$name.npz" "$step" && continue
    rm -f "$O/exports/$name.npz"; mkdir -p "$O/ckpt/$name" && cp "$O/runs/$RUN/report.json" "$O/ckpt/$name/report.json" || stop "arm $ARM: no folder for the export"
    ln -sfn "$(realpath "$O/runs/$RUN")/model_$(printf %05d "$step").pt" "$O/ckpt/$name/model.pt"
    python "$H/export405.py" "$O/exports" "$O/ckpt/$name" >> "$O/logs/export_$ARM.log" 2>&1
    good_export "$O/exports/$name.npz" "$step" || stop "arm $ARM: no good export of step $step: $(tail -n 1 "$O/logs/export_$ARM.log" | cut -c1-200)"
done
[ "$ARM" = F ] && echo "$at" > "$O/DONE_F" || echo "$reads" > "$O/DONE_G"
echo "$(date '+%F %T') JOB DONE arm $ARM; codes exported at steps $reads"
