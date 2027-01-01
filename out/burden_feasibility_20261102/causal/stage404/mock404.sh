#!/bin/bash
# Stage 404: the training and choosing job scripts themselves on made-up scans (world353.py's) in a folder laid out like the cluster's checkout (after stage 353's mock353.sh).
#   bash mock404.sh WORK CODE   (CODE: a copy of the cluster's code)
# Stage 353's own job makes the tuning scans; stage 301's trainer trains a stand-in for S; then the four tuning runs (D is killed after a save and started again), the choice, one final run, the refusals.
set -uo pipefail
cd "$(dirname "$0")/../../../.." || exit 1
ROOT=$PWD D=out/burden_feasibility_20261102 C=$PWD/out/burden_feasibility_20261102/causal PY=/home/ng24/miniconda3/envs/monai_env/bin/python W=$1 CODE=$2
[ ! -e "$W" ] || { echo "$W exists"; exit 1; }
export PYTHONDONTWRITEBYTECODE=1 PYTHONWARNINGS=ignore OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 THREADS=4
M=$W/checkout R=$W/checkout/$D
mkdir -p "$R" "$M/out/regional_pilot_20261028" "$W/bin"
cp -r "$CODE"/. "$R/"; mkdir -p "$R/stage404" "$R/stage353"
cp "$C"/stage404/{RULES.md,tune404.py,whole404.py,warm.py,job_train404.sh,job_cpu404.sh} "$R/stage404/"; cp "$C"/stage353/{tune353.py,job_cpu353.sh} "$R/stage353/"
ln -sfn "$ROOT/out/regional_pilot_20261028/shim" "$M/out/regional_pilot_20261028/shim"
for p in training models data eval utils; do [ -e "$M/$p" ] || ln -s "$ROOT/$p" "$M/$p"; done
cd "$M" || exit 1
A=$D/adni O=$D/adni/stage404; mkdir -p "$A"/{runs,logs}
for f in stage105/anchors.csv stage138/freesurfer.csv bank_n4_64/manifest.csv; do
    mkdir -p "$A/$(dirname $f)"; echo made-up > "$A/$f"; sed -i "s#adni/$f:[0-9a-f]*#adni/$f:$(sha256sum "$A/$f" | cut -c1-12)#" "$D/stage353/job_cpu353.sh" "$D/stage404/job_cpu404.sh"
done
"$PY" "$C/stage353/world353.py" bank "$A/bank_n4_96"
cp "$C/stage301/det301.py" "$W/bin/"  # alone there: a script's own folder comes first on the path, and stage 301's holds a warm.py
# python as the jobs call it, but a training runs under deterministic algorithms, and the tuning code with the made-up table and smaller numbers of people
JOBPATH=$M/$D/stage404:$M/$D/stage353:$M/$D/stage304/quick:$M/$D/stage281:$M/$D/stage187:$M/$D/stage260:$M/$D/stage90:$M/$D:$M/out/regional_pilot_20261028/shim:$M
cat > "$W/bin/python" <<EOT
#!/bin/bash
case "\$1 \${2:-}" in
    *whole333.py" train" | *whole404.py" train") exec $PY $W/bin/det301.py "\$@" ;;
    *tune353.py" prep") exec $PY $C/stage353/world353.py driver "\$@" ;;
    *tune404.py" choose") exec $PY $C/stage404/world404.py driver "\$@" ;;
    *tune404.py" "*) PYTHONPATH=$JOBPATH exec $PY $C/stage404/world404.py driver "\$@" --bank2 $A/bank_n4_96 ;;
esac
exec $PY "\$@"
EOT
chmod +x "$W/bin/python"
export PATH=$W/bin:$PATH S404_STEPS=100 S404_EVERY=50 S404_SAVE=10 S404_REBUILD=20 S404_PAUSE=1 S353_TUNE_STEPS=100
SHIM=out/regional_pilot_20261028/shim:. S=adni_n4_96_codebatch_predict0_c512_20k_j1p5_aeenc_scanonly_s42
FLAGS=(--pool tail --t1key t1 --real --rotate 3 --patch-weight 0 --contrastive-loss-type infonce --predict-weight 0 --content-units 512 --code-batches 20 --keep-checkpoints --backbone ae --cut-residual --seed 42 --jitter 1.5)
last() { tail -n 1 | cut -c21-270; }
job() { bash "$D/stage404/job_train404.sh" "$@" 2>&1; }
bash "$D/stage353/job_cpu353.sh" prep | cut -c1-250
PYTHONPATH=$D/stage301:$D/stage333:$D/stage305:$D/stage90:$D:$SHIM python "$D/stage333/whole333.py" train "$A/bank_n4_96" "$A/runs/$S" cold 100 50 "${FLAGS[@]}" --code-neighbours 31 --resume-every 10 > "$A/logs/$S.log" 2>&1
echo "S's stand-in: $(tail -n 1 "$A/logs/$S.log" | cut -c1-120)"
job final B 42 | last   # refused: nothing is chosen yet
for x in A B C; do job tune $x 42 > "$W/$x.log" & done
setsid bash "$D/stage404/job_train404.sh" tune D 42 > "$W/D.log" 2>&1 & pid=$!
RD=$O/runs/adni_n4_96_s404tune_codebatch_b64_predict0_c512_20k_j1p5_aeenc_scanonly_s42
for i in $(seq 6000); do [ -e "$RD/model_00050.pt" ] && break; kill -0 $pid 2> /dev/null || break; sleep .1; done
kill -9 -- "-$pid"; wait $pid 2> /dev/null
echo "stopped D; saves: $(ls "$RD/resume.pt" 2> /dev/null | wc -l)"
PYTHONPATH=$D/stage404:$D/stage333:$D/stage305:$D/stage90:$D:$SHIM python "$D/stage404/whole404.py" train "$A/stage353/s353_tune" "$W/unbroken_j1p5_" cold 100 50 "${FLAGS[@]}" --code-neighbours 63 --batch-size 64 > "$W/unbroken.log" 2>&1 &
job tune D 42 >> "$W/D.log"; wait
for x in A B C D; do tail -n 2 "$W/$x.log" | cut -c1-270; done
echo "unbroken: $(tail -n 1 "$W/unbroken.log" | cut -c1-120); resume lines in D's log: $(grep -ac '^resumed at step' "$O/logs/$(basename "$RD").log")"
bash "$D/stage404/job_cpu404.sh" | cut -c1-270
arm=$(cat "$O/CHOICE"); echo "chosen $arm"
job final A 42 | last   # refused: A never has a final run
if [ "$arm" = A ]; then arm=B; echo B > "$O/CHOICE"; echo "(for this rehearsal alone the choice is set to B, so that a final run is tried)"; fi
for x in B C D; do [ $x = "$arm" ] || job final $x 42 | last; done
job final "$arm" 42 > "$W/final.log"; tail -n 2 "$W/final.log" | cut -c1-270
before=$(ls -l --time-style=full-iso "$O/exports" | sha256sum); job final "$arm" 42 | last; job tune A 42 | last
[ "$before" = "$(ls -l --time-style=full-iso "$O/exports" | sha256sum)" ] && echo "a second start changes nothing"
job tune E 42 | last; job tune A 1 | last; job final "$arm" 3 | last
echo "folders outside stage404 touched by this stage's jobs: $(ls -d "$A"/runs/*s404* "$A"/logs/*s404* 2> /dev/null | wc -l)"
"$PY" "$C/stage404/check_mock404.py" "$O" "$A" "$W" "$(basename "$RD")" "$arm"
