#!/bin/bash
# Stage 353: both job scripts on made-up scans in a folder laid out like the cluster's checkout; processor only.   bash mock353.sh WORK CODE   (CODE: a copy of the cluster's code)
# The tuning scans, stage 344's autoencoder, the three tuning runs (B is killed after a save and started again), the choice, one final run, and the refusals.
set -uo pipefail
cd "$(dirname "$0")/../../../.." || exit 1
ROOT=$PWD D=out/burden_feasibility_20261102 C=$PWD/out/burden_feasibility_20261102/causal PY=/home/ng24/miniconda3/envs/monai_env/bin/python W=$1 CODE=$2
[ ! -e "$W" ] || { echo "$W exists"; exit 1; }
export PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES= PYTHONWARNINGS=ignore OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 THREADS=4
M=$W/checkout R=$W/checkout/$D
mkdir -p "$R" "$M/out/regional_pilot_20261028" "$W/bin"
cp -r "$CODE"/. "$R/"; mkdir -p "$R/stage353"; cp "$C"/stage353/{tune353.py,whole353.py,warm.py,job_train353.sh,job_cpu353.sh} "$R/stage353/"
ln -s "$ROOT/out/regional_pilot_20261028/shim" "$M/out/regional_pilot_20261028/shim"
for p in training models data eval utils; do ln -s "$ROOT/$p" "$M/$p"; done
cd "$M" || exit 1
A=$D/adni O=$D/adni/stage353; mkdir -p "$A"/{runs,logs}
for f in stage105/anchors.csv stage138/freesurfer.csv bank_n4_64/manifest.csv; do
    mkdir -p "$A/$(dirname $f)"; echo made-up > "$A/$f"; sed -i "s#adni/$f:[0-9a-f]*#adni/$f:$(sha256sum "$A/$f" | cut -c1-12)#" "$D/stage353/job_cpu353.sh"
done
"$PY" "$C/stage353/world353.py" bank "$A/bank_n4_96"
cp "$C/stage301/det301.py" "$W/bin/"  # alone there: a script's own folder comes first on the path, and stage 301's holds a warm.py
# python as the jobs call it, but a training runs under deterministic algorithms, and tune353.py with the made-up table and smaller numbers of people
cat > "$W/bin/python" <<EOT
#!/bin/bash
case "\$1 \${2:-}" in
    *whole333.py" train" | *whole353.py" train") exec $PY $W/bin/det301.py "\$@" ;;
    *tune353.py" prep" | *tune353.py" choose") exec $PY $C/stage353/world353.py driver "\$@" ;;
    *tune353.py" "*) PYTHONPATH=$M/$D/stage304/quick:$M/$D/stage281:$M/$D/stage187:$M/$D/stage260:$M/$D/stage90:$M/$D:$M/out/regional_pilot_20261028/shim:$M exec $PY $C/stage353/world353.py driver "\$@" --bank2 $A/bank_n4_96 ;;
esac
exec $PY "\$@"
EOT
chmod +x "$W/bin/python"
export PATH=$W/bin:$PATH S353_TUNE_STEPS=100 S353_STEPS=100 S353_EXPORTS="50 100" S353_EVERY=50 S353_SAVE=10 S353_REBUILD=20 S353_PAUSE=1
SHIM=out/regional_pilot_20261028/shim:. Q=adni_n4_96_codebatch_predict0_c512_20k_j1p5_aerecon_scanonly_s42
FLAGS=(--pool tail --t1key t1 --real --rotate 3 --patch-weight 0 --contrastive-loss-type infonce --predict-weight 0 --content-units 512 --keep-checkpoints --backbone ae --cut-residual --seed 42)
last() { tail -n 1 | cut -c21-250; }
job() { bash "$D/stage353/job_train353.sh" "$@" 2>&1; }
bash "$D/stage353/job_cpu353.sh" prep | cut -c1-250
PYTHONPATH=$D/stage301:$D/stage305:$D/stage90:$D:$SHIM python "$D/stage333/whole333.py" train "$A/bank_n4_96" "$A/runs/$Q" cold 100 50 "${FLAGS[@]}" --code-batches 20 --code-neighbours 31 --jitter 1.5 --recon-only --resume-every 10 > "$A/logs/$Q.log" 2>&1
echo "Q: $(tail -n 1 "$A/logs/$Q.log" | cut -c1-120)"
job final A 42 | last
job tune A 42 > "$W/A.log" &
wait
tail -n 2 "$W/A.log" | cut -c1-250
setsid bash "$D/stage353/job_train353.sh" tune B 42 > "$W/B.log" 2>&1 & pid=$!
RB=$A/runs/adni_n4_96_s353tune_uniform_predict0_c512_20k_j1p5_aerecon_scanonly_s42
for i in $(seq 3000); do [ -e "$RB/model_00050.pt" ] && break; kill -0 $pid 2> /dev/null || break; sleep .1; done
kill -9 -- "-$pid"; wait $pid 2> /dev/null
echo "stopped B; saves: $(ls "$RB/resume.pt" 2> /dev/null | wc -l)"
job tune C 42 > "$W/C.log" &
PYTHONPATH=$D/stage301:$D/stage333:$D/stage305:$D/stage90:$D:$SHIM python "$D/stage333/whole333.py" train "$O/s353_tune" "$W/unbroken_j1p5_" cold 100 50 "${FLAGS[@]}" --uniform --jitter 1.5 --recon-only > "$W/unbroken.log" 2>&1 &
job tune B 42 >> "$W/B.log"; wait; tail -n 2 "$W/B.log" | cut -c1-250; tail -n 2 "$W/C.log" | cut -c1-250
echo "unbroken: $(tail -n 1 "$W/unbroken.log" | cut -c1-120)"
bash "$D/stage353/job_cpu353.sh" choose | cut -c1-250
arm=$(cat "$O/CHOICE"); echo "chosen $arm"
for x in A B C; do [ $x = "$arm" ] || job final $x 42 | last; done
job final "$arm" 42 > "$W/final.log"; tail -n 2 "$W/final.log" | cut -c1-250
before=$(ls -l --time-style=full-iso "$O/exports" | sha256sum); job final "$arm" 42 | last
[ "$before" = "$(ls -l --time-style=full-iso "$O/exports" | sha256sum)" ] && echo "a second start changes nothing"
job tune D 42 | last; job tune A 1 | last; job final "$arm" 3 | last
# a loss that does not halve (the real gate), a run with other shifts, and a code trained on a left-out person are refused
rep() { "$PY" "$D/stage353/tune353.py" run "$A/runs/$1/report.json" "$A/logs/$1.log" "$A/runs/$Q/report.json" tune B 42 100 50 "$W/x.json" 2>&1 | cut -c1-200; }
RN=$(basename "$RB"); rep "$RN"
cp "$RB/report.json" "$W/keep.json"; sed -i 's/"jitter": "1.5"/"jitter": "3.0"/' "$RB/report.json"; rep "$RN"; cp "$W/keep.json" "$RB/report.json"
"$PY" "$C/stage353/check_mock353.py" "$O" "$A" "$W" "$RN"
