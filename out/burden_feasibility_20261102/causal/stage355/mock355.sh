#!/bin/bash
# Stage 355: the pilot's jobs on made-up scans, in a folder laid out like the cluster's checkout; processor only.   bash mock355.sh WORK CODE > mock355.log   (CODE: a copy of the cluster's code)
# One contrastive run (killed after a save and started again), the autoencoder in all three set-ups, the refusals; then the scoring on made-up codes with known answers, twice.
# Nothing is deleted: the outputs of one round are moved into WORK/aside_* before the next.
set -uo pipefail
cd "$(dirname "$0")/../../../.." || exit 1
echo 600 > /proc/self/oom_score_adj
ROOT=$PWD D=out/burden_feasibility_20261102 C=$PWD/out/burden_feasibility_20261102/causal PYBIN=/home/ng24/miniconda3/envs/monai_env/bin W=${1:?} CODE=${2:?}
REST=${REST:-0}  # REST=1: only the scoring half, in the folder of a rehearsal whose first half is done
[ $REST = 1 ] || [ ! -e "$W" ] || { echo "$W exists"; exit 1; }
export PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES= PYTHONWARNINGS=ignore PATH=$PYBIN:$PATH S355_THREADS=4 MALLOC_MMAP_MAX_=0 MALLOC_TRIM_THRESHOLD_=100000000000
M=$W/checkout
if [ $REST = 0 ]; then
mkdir -p "$M/$D" "$M/out/regional_pilot_20261028"
cp -r "$CODE"/. "$M/$D/"; mkdir -p "$M/$D/stage355"; cp "$C"/stage355/{spots355.py,pilot355.py,next355.py,recount_pilot355.py,job_train355.sh,job_cpu355.sh} "$M/$D/stage355/"
ln -s "$ROOT/out/regional_pilot_20261028/shim" "$M/out/regional_pilot_20261028/shim"
for p in training models data eval utils; do ln -s "$ROOT/$p" "$M/$p"; done
fi
cd "$M" || exit 1
A=$D/adni O=$D/adni/stage355; mkdir -p "$A"/{runs,logs,stage353,bank_n4_64}
SHIM=out/regional_pilot_20261028/shim:. bad=0
READ=$D/stage355:$D/stage345:$D/stage343:$D/stage340:$D/stage330:$D/stage317:$D/stage305:$D/stage281:$D/stage260:$D/stage222:$D/stage251:$D/stage187:$D/stage288:$D/stage90:$D:$SHIM
expect() { if grep -q -- "$2" <<< "$1"; then echo "ok: $(tail -n 1 <<< "$1" | cut -c1-260)"; else echo "WRONG, wanted '$2': $(tail -n 2 <<< "$1" | cut -c1-300)"; bad=1; fi; }
if [ $REST = 0 ]; then
python "$C/stage353/world353.py" bank "$A/bank_n4_96"
PYTHONPATH=$READ python "$C/stage355/world355.py" banks "$A" || bad=1
export S355_STEPS=100 S355_EVERY=50 S355_SAVE=10 S355_REBUILD=20 S355_PAUSE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
sed -i 's/OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8/OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4/' "$D/stage355/job_train355.sh"
FLAGS=(--pool tail --t1key t1 --real --rotate 3 --patch-weight 0 --contrastive-loss-type infonce --predict-weight 0 --content-units 512 --keep-checkpoints --backbone ae --cut-residual --seed 42 --jitter 1.5)
N=adni_n4_96_codebatch_predict0_c512_20k_j1p5
partner() { PYTHONPATH=$D/stage301:$D/stage305:$D/stage90:$D:$SHIM python "$D/stage333/whole333.py" train "$A/bank_n4_96" "$A/runs/$1" cold 100 50 "${FLAGS[@]}" --code-batches 20 --code-neighbours 31 "${@:2}" --resume-every 10 > "$A/logs/$1.log" 2>&1; echo "$1: $(tail -n 1 "$A/logs/$1.log" | cut -c1-100)"; }
partner ${N}_aeenc_scanonly_s42 & partner ${N}_aerecon_scanonly_s42 --recon-only & wait
job() { bash "$D/stage355/job_train355.sh" "$@" 2>&1; }
expect "$(job con_12)" "no such run"
expect "$(job con_8)" "no scans at"
expect "$(job ae_32)" "has not chosen the autoencoder's set-up"
setsid bash "$D/stage355/job_train355.sh" con_32 > "$W/con.log" 2>&1 & pid=$!
RC=$A/runs/adni_n4_96_spots32_codebatch_predict0_c512_20k_j1p5_aeenc_scanonly_s42
for i in $(seq 6000); do [ -e "$RC/model_00050.pt" ] && break; kill -0 $pid 2> /dev/null || break; sleep .1; done
kill -9 -- "-$pid"; wait $pid 2> /dev/null; echo "stopped con_32; saves: $(ls "$RC/resume.pt" 2> /dev/null | wc -l)"
echo C > "$A/stage353/CHOICE"
job con_32 > "$W/con2.log" & job ae_32 > "$W/aeC.log" & wait
expect "$(cat "$W/con2.log")" "JOB DONE con_32"; expect "$(cat "$W/aeC.log")" "JOB DONE ae_32"
grep -a "continued on" "$A/logs/$(basename "$RC").log" | cut -c1-120
echo A > "$A/stage353/CHOICE"; expect "$(job ae_16)" "JOB DONE ae_16"
echo B > "$A/stage353/CHOICE"; expect "$(job ae_16x4)" "JOB DONE ae_16x4"
expect "$(job con_32)" "done before this start"
ls "$A/runs"
# the network at step 0 is the trainer's own: one step with a learning rate of almost nothing leaves it there
PYTHONPATH=$D/stage353:$D/stage333:$D/stage305:$D/stage90:$D:$SHIM python "$D/stage353/whole353.py" train "$O/bank_spots32" "$W/still_j1p5_" cold 1 1 "${FLAGS[@]}" --uniform --lr 1e-30 > "$W/still.log" 2>&1
python - "$W/still_j1p5_/model_00001.pt" "$O/ckpt/con_32_step00000/model.pt" "$O/ckpt/ae_32_step00000/model.pt" "$RC/model_00050.pt" <<'P' || bad=1
import sys, torch
x = [torch.load(f, map_location="cpu", weights_only=False) for f in sys.argv[1:]]
far = lambda a, b: max(float((a[p][k].double() - b[p][k].double()).abs().max()) for p in ("model", "pool") for k in a[p] if a[p][k].numel())
d = [far(x[0], y) for y in x[1:]]
print(f"step 0 rebuilt against the trainer's own: contrastive {d[0]:.1e}, autoencoder {d[1]:.1e}; the network after 50 steps {d[2]:.1e}")
sys.exit(not (max(d[:2]) < 1e-9 < d[2]))
P
# a run with other shifts is refused
sed 's/"jitter": "1.5"/"jitter": "3.0"/' "$RC/report.json" > "$W/other.json"
expect "$(PYTHONPATH=$D/stage355 python "$D/stage355/pilot355.py" run "$W/other.json" "$A/logs/$(basename "$RC").log" "$A/runs/${N}_aeenc_scanonly_s42/report.json" con_32 - 100 50 "$W/x.json" 2>&1)" "in more than it should"
fi
# the scoring, on made-up codes with known answers
unset S355_STEPS S355_EVERY
for world in good weak; do
    mkdir -p "$W/aside_$REST$world"
    for x in exports parts lows curves DONE_banks DONE_score pilot.json pilot.txt; do [ -e "$O/$x" ] && mv "$O/$x" "$W/aside_$REST$world/"; done
    mkdir -p "$O"/{parts,lows}
    tags=$(PYTHONPATH=$READ python "$C/stage355/world355.py" codes "$A" $world)
    expect "$(bash "$D/stage355/job_cpu355.sh" banks 2>&1)" "CPU JOB DONE banks"
    echo "wanted before any run: $(python "$D/stage355/next355.py" "$A" | tr '\n' ' ')"
    expect "$(bash "$D/stage355/job_cpu355.sh" score 2>&1)" "runs are missing"
    for t in $tags; do PYTHONPATH=$READ python "$D/stage355/pilot355.py" read "$O/parts/$t.npz" "$t" --adni "$A" | tail -n 1; echo "wanted now: $(python "$D/stage355/next355.py" "$A" | tr '\n' ' ')"; done
    expect "$(bash "$D/stage355/job_cpu355.sh" score 2>&1)" "CPU JOB DONE score"
    cat "$O/pilot.txt" "$O/logs/recount_pilot.log"
    if [ $world = good ]; then
        grep -q '^PICK: 32 spots' "$O/pilot.txt" || bad=1
        mv "$O/DONE_score" "$W/first_DONE_score_$REST"; sed -i 's/"last": 0.1/"last": 1.9/' "$O/curves/con_32.json"; expect "$(bash "$D/stage355/job_cpu355.sh" score 2>&1)" "a gate does not pass"
    else
        grep -q '^THE PILOT ENDS' "$O/pilot.txt" || bad=1
        python - "$O/pilot.json" "$W/changed.json" <<'P'
import json, sys
d = json.load(open(sys.argv[1])); d["reads"]["con_32"]["t1"][-1] += 0.001; json.dump(d, open(sys.argv[2], "w"))
P
        expect "$(PYTHONPATH=$READ python "$D/stage355/recount_pilot355.py" "$W/changed.json" --adni "$A" --procs 2)" "RECOUNT DISAGREES"
    fi
done
[ $bad = 0 ] && echo "MOCK 355 PASSES" || echo "MOCK 355 FAILS"
