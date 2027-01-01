"""Writes the training job with the checksums of what it runs."""
import hashlib
from pathlib import Path

H = Path(__file__).resolve().parent
C = H.parent
D = C.parent
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()[:12]
mine = [f"stage468/{f}:{sha(H / f)}" for f in ("NOTES.md", "warm.py", "local468.py", "whole468.py", "after468.py")]
old = [f"stage{f}:{sha(C / ('stage' + f))}" for f in ("333/whole333.py", "305/region305.py", "301/run_resumable.sh", "301/resume301.py", "228/warm.py", "228/export228.py", "420/style420.py", "384/export384.py")]
text = r'''#!/bin/bash
# Stage 468 (rules: causal/stage468/NOTES.md), one training: job_train468.sh ARM (S or R), seed 42, then its codes and exchanged rebuildings. Written by make_job468.py.
# Always exits 0 (a non-zero exit makes Run:ai start the pod again); the last line says how it ended. Time over all its starts: S 8,500 s, R 5,900 s, together 4 GPU hours.
set -uo pipefail
cd "$(dirname "$0")/../../.." || exit 0
D=out/burden_feasibility_20261102; A=$D/adni H=$D/stage468 O=$D/adni/stage468 ARM=${1:-}
stop() { echo "$(date '+%F %T') JOB FAILED: $*"; exit 0; }
case "$ARM" in S) KIND=style468 LIMIT=8500 ;; R) KIND=own468 LIMIT=5900 ;; *) stop "ARM is S or R" ;; esac
LIMIT=${S468_LIMIT:-$LIMIT} STEPS=${S468_STEPS:-20000} EVERY=${S468_EVERY:-2000} SAVE=${S468_SAVE:-1000} REBUILD=${S468_REBUILD:-500}
for pair in @FILES@; do
    [ "$(sha256sum "$D/${pair%%:*}" 2> /dev/null | cut -c1-12)" = "${pair##*:}" ] || stop "${pair%%:*} is not ${pair##*:}"
done
mkdir -p "$O"/{logs,ckpt,exports,curves,aside} "$A"/{runs,logs}
[ -e "$O/DONE_$ARM" ] && { echo "$(date '+%F %T') JOB DONE $ARM (done before this start)"; exit 0; }
gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader 2> /dev/null | head -n 1)
[ -n "${S468_LIMIT:-}" ] || [[ "$gpu" == *V100* ]] || stop "the card is '$gpu', not a V100"
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 PYTHONWARNINGS=ignore
SHIM=out/regional_pilot_20261028/shim:.
used=$(cat "$O/seconds_$ARM" 2> /dev/null || echo 0); t0=$SECONDS
( while sleep 20; do echo $((used + SECONDS - t0)) > "$O/seconds_$ARM"; done ) & clock=$!
trap 'kill $clock 2> /dev/null; echo $((used + SECONDS - t0)) > "$O/seconds_$ARM"' EXIT
left() { echo $((LIMIT - used - SECONDS + t0)); }
echo "$(date '+%F %T') START stage 468 $ARM on $(hostname); gpu $gpu; $used s in earlier starts"
N=adni_n4_96_codebatch_predict0_ E=c512_20k_j1p5_aeenc_scanonly_s42
RUN=$N${KIND}_$E PARTNER=$N$E LOG=$O/logs/train_$ARM.log
FLAGS=(--pool tail --t1key t1 --real --rotate 3 --patch-weight 0 --contrastive-loss-type infonce --predict-weight 0 --content-units 512
    --code-batches "$REBUILD" --code-neighbours 31 --keep-checkpoints --backbone ae --cut-residual --seed 42 --jitter 1.5)
for try in 1 2; do
    grep -qax DONE "$LOG" 2> /dev/null && [ -e "$A/runs/$RUN/report.json" ] && break
    [ "$(left)" -gt 0 ] || stop "$ARM: its time is used up"
    HEADER="$(date '+%F %T') $RUN on $(hostname) ($gpu)" PYTHONPATH=$H:$D/stage333:$D/stage305:$D/stage90:$D:$SHIM PY=python \
        timeout "$(left)" bash "$D/stage301/run_resumable.sh" "$LOG" "$A/runs/$RUN" "$O/aside" -- \
        python "$H/whole468.py" train $ARM "$A/bank_n4_96" "$A/runs/$RUN" cold "$STEPS" "$EVERY" "${FLAGS[@]}" --resume-every "$SAVE"
    status=$?
    [ $status = 124 ] && stop "$ARM: its time is used up at $(grep -a '^step' "$LOG" | tail -n 1 | cut -c1-10)"
done
grep -qax DONE "$LOG" || stop "$ARM: the trainer stopped twice (last status $status)"
said=$(python "$H/whole468.py" check $ARM "$A/runs/$RUN/report.json" "$LOG" "$A/runs/$PARTNER/report.json" "$STEPS" "$EVERY" "$O/curves/$ARM.json" 2>&1) || stop "$ARM: $(tail -n 1 <<< "$said" | cut -c1-250)"
echo "$(date '+%F %T') $said; $(grep -a '^step' "$LOG" | grep -a 's/step' | tail -n 1 | cut -c1-200)"
name=${RUN}_step$(printf %05d "$STEPS")
if [ ! -s "$O/exports/$name.npz" ]; then
    mkdir -p "$O/ckpt/$name"; cp "$A/runs/$RUN/report.json" "$O/ckpt/$name/"; ln -sfn "$(realpath "$A/runs/$RUN")/model_$(printf %05d "$STEPS").pt" "$O/ckpt/$name/model.pt"
    rm -rf "$O/exports/new_$ARM"; mkdir "$O/exports/new_$ARM"
    PYTHONPATH=$D/stage228:$D/stage90:$D:$SHIM python "$D/stage228/export228.py" "$O/exports/new_$ARM" "$O/ckpt/$name" > "$O/logs/export_$ARM.log" 2>&1 && mv "$O/exports/new_$ARM/$name.npz" "$O/exports/" || stop "$ARM: the export"
fi
PYTHONPATH=$H:$D/stage420:$D/stage384:$D/stage90:$D:$SHIM python "$H/after468.py" $ARM "$O/ckpt/$name" "$O/exports/$name.npz" "$A" "$O" > "$O/logs/after_$ARM.log" 2>&1
grep -q "^AFTER DONE" "$O/logs/after_$ARM.log" || stop "$ARM: after the training: $(tail -n 1 "$O/logs/after_$ARM.log" | cut -c1-200)"
[ "$(cat "$O/logs/after_$ARM.log" "$O/curves/$ARM.json" | grep -a -c -E '[0-9]{3}_S_[0-9]{3,5}')" = 0 ] || stop "$ARM: an output names a person"
touch "$O/DONE_$ARM"
echo "$(date '+%F %T') JOB DONE $ARM; $((used + SECONDS - t0)) s; $(grep '^rebuilding' "$O/logs/after_$ARM.log" | cut -c1-420)"
'''
(H / "job_train468.sh").write_text(text.replace("@FILES@", " ".join(mine + old)))
print("job_train468.sh written")
