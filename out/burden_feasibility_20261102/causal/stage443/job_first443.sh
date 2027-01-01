#!/bin/bash
# Stage 443 (rules: causal/stage443/NOTES.md), the first job with a graphics card: the rehearsal (gate P for small matches, seed 42; 100 steps with 1,024 numbers), then the codes at step 20,000 of 18 saved
# 1 mm networks (stages 313 and 315). No network is trained beyond that. At most 3,600 s over all its starts. Files with one row a person stay in adni/stage443. Always exits 0. Written by make_jobs443.py.
set -uo pipefail
cd "$(dirname "$0")/../../.." || exit 0
D=out/burden_feasibility_20261102
A=${S443_ADNI:-$D/adni} H=$D/stage443
O=$A/stage443
stop() { echo "$(date '+%F %T') JOB FAILED: $*"; exit 0; }
export S421_BOXES=${S443_BOXFILE:-$D/stage421/boxes421.npz}
for pair in stage443/NOTES.md:2ba8b6dcc7dd stage443/export443.py:662e06786c3b stage421/boxes421.npz:c991a818952a stage406/export406.py:33e2d72541cd stage400/export400.py:046193e35a76 stage384/export384.py:45f8d9f841ec stage443/check443.py:1eb60cb8fbe7 stage421/local421.py:9c544a9d9baa stage421/warm.py:24518f19c93e stage421/whole421.py:f14a84369798 stage415/local415.py:97ef4359c192 stage90/adni_width.py:04369a9e05ec adni/stage313/exports/adni_n4_192_codebatch_predict0_c64_20k_j3_aeenc5_scanonly_s2_step20000.npz:60c2195701a5 adni/stage313/exports/adni_n4_192_codebatch_predict0_c256_20k_j3_aeenc5_scanonly_s2_step20000.npz:a1a6fbe8ad27 adni/stage315/exports/adni_n4_192_codebatch_predict0_c64_20k_j3_aerecon5_scanonly_s2_step20000.npz:28dc0f44e051 adni/stage315/exports/adni_n4_192_codebatch_predict0_c256_20k_j3_aerecon5_scanonly_s2_step20000.npz:e7d2f3f4760d adni/stage406/ce42.npz:5f2f9226934f adni/runs/adni_n4_192_codebatch_predict0_c64_20k_j3_aeenc5_scanonly_s42/model_20000.pt:9b7f23b2a914 adni/runs/adni_n4_192_codebatch_predict0_c64_20k_j3_aeenc5_scanonly_s1/model_20000.pt:7065fb45d581 adni/runs/adni_n4_192_codebatch_predict0_c64_20k_j3_aeenc5_scanonly_s2/model_20000.pt:fc61661257de adni/runs/adni_n4_192_codebatch_predict0_c64_20k_j3_aerecon5_scanonly_s42/model_20000.pt:be2c5062c97f adni/runs/adni_n4_192_codebatch_predict0_c64_20k_j3_aerecon5_scanonly_s1/model_20000.pt:58628b27af7b adni/runs/adni_n4_192_codebatch_predict0_c64_20k_j3_aerecon5_scanonly_s2/model_20000.pt:666cf49d4f0f adni/runs/adni_n4_192_codebatch_predict0_c128_20k_j3_aeenc5_scanonly_s42/model_20000.pt:22dc7b35c65e adni/runs/adni_n4_192_codebatch_predict0_c128_20k_j3_aeenc5_scanonly_s1/model_20000.pt:1fbb2c6a90ba adni/runs/adni_n4_192_codebatch_predict0_c128_20k_j3_aeenc5_scanonly_s2/model_20000.pt:e31b271c0259 adni/runs/adni_n4_192_codebatch_predict0_c128_20k_j3_aerecon5_scanonly_s42/model_20000.pt:d87e42018dc2 adni/runs/adni_n4_192_codebatch_predict0_c128_20k_j3_aerecon5_scanonly_s1/model_20000.pt:2d202218f5ad adni/runs/adni_n4_192_codebatch_predict0_c128_20k_j3_aerecon5_scanonly_s2/model_20000.pt:28ac15b23187 adni/runs/adni_n4_192_codebatch_predict0_c256_20k_j3_aeenc5_scanonly_s42/model_20000.pt:18d4cb613f25 adni/runs/adni_n4_192_codebatch_predict0_c256_20k_j3_aeenc5_scanonly_s1/model_20000.pt:de557063391c adni/runs/adni_n4_192_codebatch_predict0_c256_20k_j3_aeenc5_scanonly_s2/model_20000.pt:94acf0454af2 adni/runs/adni_n4_192_codebatch_predict0_c256_20k_j3_aerecon5_scanonly_s42/model_20000.pt:c2a51f1506a1 adni/runs/adni_n4_192_codebatch_predict0_c256_20k_j3_aerecon5_scanonly_s1/model_20000.pt:b939f4f65428 adni/runs/adni_n4_192_codebatch_predict0_c256_20k_j3_aerecon5_scanonly_s2/model_20000.pt:af235cb082e5; do
    [ "$(sha256sum "$D/${pair%%:*}" 2> /dev/null | cut -c1-12)" = "${pair##*:}" ] || stop "${pair%%:*} is not ${pair##*:}"
done
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 THREADS=8 PYTHONWARNINGS=ignore
SHIM=out/regional_pilot_20261028/shim:.
LOOK=$H:$D/stage406:$D/stage400:$D/stage384:$D:$SHIM
mkdir -p "$O"/{logs,repeat} || stop "no folder"
gpu=$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>&1 | head -n 1)
echo "$(date '+%F %T') START stage 443, rehearsal and saved codes, on $(hostname); gpu $gpu"
[ -e "$O/DONE_first" ] && { echo "$(date '+%F %T') JOB DONE first (done before this start)"; exit 0; }
mem=$(sed -nE 's/.*, ([0-9]+) MiB.*/\1/p' <<< "$gpu"); [ -z "$mem" ] || [ "$mem" -ge 30000 ] || stop "a card of $mem MiB is too small"
used=$(cat "$O/seconds_first" 2> /dev/null || echo 0); used=${used:-0}
left() { echo $((3600 - used - SECONDS)); }
(while sleep 10; do echo $((used + SECONDS)) > "$O/seconds_first.new" && mv "$O/seconds_first.new" "$O/seconds_first"; done) & clock=$!
trap 'kill $clock 2> /dev/null' EXIT
[ "$(left)" -gt 60 ] || stop "its 3,600 s of graphics card are used up"
FLAGS=(--pool tail --t1key t1 --real --jitter 3 --rotate 3 --patch-weight 0 --contrastive-loss-type infonce --predict-weight 0
    --code-batches "${S443_REBUILD:-500}" --code-neighbours 31 --keep-checkpoints --backbone ae --cut-residual --resume --fifth-conv --seed 42)
try() { # UNITS STEPS: a run that is thrown away
    old=$O/repeat/first_small256w4_c$1_j3_s42 log=$O/logs/first_c$1.log; rm -rf "$old"
    PYTHONPATH=$D/stage421:$D/stage415:$D/stage90:$D:$SHIM timeout "$(left)" python "$D/stage421/whole421.py" train 4 "$A/bank_n4_192" "$old" cold "$2" "$2" "${FLAGS[@]}" --content-units "$1" > "$log" 2>&1
    grep -qax DONE "$log" || stop "$1 numbers: $2 steps did not finish: $(tail -n 1 "$log" | cut -c1-200)"
    rm -rf "$old"; echo "$(date '+%F %T') $1 numbers, $2 steps: $(grep -a 's/step' "$log" | tail -n 1 | cut -c1-120); $(grep -a '^most memory' "$log")"
}
S=adni_n4_192_codebatch_predict0_small256w4_c512_20k_j3_aeenc5_scanonly_s42 gate=$O/repeat_small_s42.json
if ! grep -q '"passes": true' "$gate" 2> /dev/null; then
    try 512 500
    said=$(python "$H/check443.py" same "$A/logs/$S.log" "$A/runs/$S/report.json" "$O/logs/first_c512.log" "$gate" 2>&1) || stop "$said"
    echo "$(date '+%F %T') $said"
fi
[ -e "$O/logs/first_c1024.log" ] && grep -qax DONE "$O/logs/first_c1024.log" || try 1024 100
S443_LIMIT=$(left) PYTHONPATH=$LOOK python "$H/export443.py" saved "$A" "$O" "$S421_BOXES" > "$O/logs/saved.log" 2>&1
tail -n 1 "$O/logs/saved.log" | grep -q '^CODES WRITTEN 18' || stop "$(tail -n 1 "$O/logs/saved.log" | cut -c1-300)"
[ "$(cat "$O"/logs/{saved,first_c512,first_c1024}.log | grep -a -c -E '[0-9]{3}_S_[0-9]{3,5}' || true)" = 0 ] || stop "a log holds a subject ID"
grep -a 'gate E' "$O/logs/saved.log"
echo $((used + SECONDS)) > "$O/DONE_first"
echo "$(date '+%F %T') JOB DONE first, $((used + SECONDS)) s of graphics card in all"
