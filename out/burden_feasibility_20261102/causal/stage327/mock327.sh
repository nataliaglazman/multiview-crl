#!/bin/bash
# Stage 327: job327.sh from start to finish on made-up people, in a folder laid out like the cluster's checkout, on the CPU.
#   CLUSTER_ADNI_WIDTH=the cluster's stage90/adni_width.py bash mock327.sh MOCK319_RUNS WORK_FOLDER
# MOCK319_RUNS: adni/runs of stage 319's mock (its small trained networks).
set -uo pipefail
cd "$(dirname "$0")/../../../.." || exit 1
D=out/burden_feasibility_20261102 C=$PWD/out/burden_feasibility_20261102/causal RUNS=$(realpath "$1") W=$2
M=$W/checkout R=$W/checkout/$D
rm -rf "$W"; mkdir -p "$R"/{stage327,stage319,stage228,stage187,stage251,stage90} "$M/out/regional_pilot_20261028"
W=$(realpath "$W") M=$(realpath "$M") R=$(realpath "$R") A=$(realpath "$W")/checkout/$D/adni
cp "$C"/stage327/{codes327.py,score327.py,rates.csv,job327.sh} "$R/stage327/"; cp "$C"/stage319/{pair319.py,score319.py} "$R/stage319/"
cp "$C"/stage228/{warm.py,export228.py} "$R/stage228/"; cp "$C"/stage187/*.py "$R/stage187/"; cp "$C/stage251/score251.py" "$R/stage251/"
cp $D/*.py "$R/"; rm -f "$R/adni_width.py"; mv "$R/panel_check.py" "$R/stage90/"; cp "$CLUSTER_ADNI_WIDTH" "$R/stage90/adni_width.py"
cp -r $D/reference "$R/reference"; ln -s "$PWD/out/regional_pilot_20261028/shim" "$M/out/regional_pilot_20261028/shim"
for p in training models data eval utils; do ln -s "$PWD/$p" "$M/$p"; done
export PATH=$HOME/miniconda3/envs/monai_env/bin:$PATH CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 PYTHONWARNINGS=ignore OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export S327_SEEDS="42 1" S327_STEPS="10 20" S327_WORKERS=2 S327_CORES=${CORES:-3}
bad=""
python "$C/stage327/mock327.py" lay "$A" "$RUNS" || bad="$bad lay"
job() { bash "$R/stage327/job327.sh" 2>&1 | cut -c1-240 | tee -a "$W/job.log" | tail -n 1; }
[[ "$(S327_CODES_ONLY=1 job)" == *"JOB DONE (codes only)" ]] || bad="$bad codes"
echo "codes made: $(ls "$A"/stage327/codes/*.npz | wc -l)"
( cd "$M" && for x in S:20 F:10; do for s in 42 1; do
    n=adni_visits_${x%%:*}_codebatch_predict0_c512_10k_j3_aeenc_scanonly_s$s k=${x##*:}; f=$W/ckpt/${n}_step000$k
    mkdir -p "$f"; cp "$A/runs/$n/report.json" "$f/"; ln -s "$A/runs/$n/model_000$k.pt" "$f/model.pt"
    PYTHONPATH=$D/stage228:$D/stage90:$D:out/regional_pilot_20261028/shim:. python $D/stage319/pair319.py export "$A/stage319/visits" "$A/stage319/exports" "$f" || exit 1
done; done ) > "$W/export319.log" 2>&1 || bad="$bad export319"
python "$C/stage327/mock327.py" answer "$A" > "$W/answer.log" 2>&1 || bad="$bad answer"
[[ "$(job)" == *"JOB DONE" ]] || bad="$bad job"
echo "second run: $(grep -c 'was there' "$A/stage327/logs/codes.log") codes were there already"
python "$C/stage327/mock327.py" check "$A" || bad="$bad check"
python "$C/stage327/rules327.py" "$A/stage327/out/reads.npz" "$A/stage327/out/gates.json" "$C/stage327/rates.csv" "$W/score.json" "$W/rules.txt" || bad="$bad rules"
echo "998_S_0001 was read" >> "$A/stage327/logs/codes.log"
[[ "$(job)" == *"holds a subject ID" ]] || bad="$bad id"
echo "# changed" >> "$R/stage187/recross.py"
[[ "$(job)" == *"JOB FAILED: stage187/recross.py is not"* ]] || bad="$bad checksum"
grep -E "JOB|CODES|SCORE" "$W/job.log"
[ -z "$bad" ] && echo "MOCK 327 PASSES" || echo "MOCK 327 FAILS:$bad"
