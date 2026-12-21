#!/bin/bash
# Run from the PC, only after the user authorises submission. DRY=1 uses local checks only.
set -euo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
S=$D/causal/stage282
HOST=${HOST:-aicheadnode}
REPO=/nfs/home/nglazman/crl-2/multiview-crl
R=$REPO/$D
PY=${PY:-$HOME/miniconda3/envs/monai_env/bin/python}
export PYTHONPATH=$PWD/$S:$PWD/$D/causal/stage274:$PWD/$D/causal/stage222:$PWD/$D:$PWD/out/regional_pilot_20261028/shim:$PWD
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
"$PY" "$S/make_warm282.py" --check
(cd "$S" && "$PY" -m unittest -q test_stage282)
for file in job_train.sh job_score.sh submit_s282.sh wait_s282.sh deploy_s282.sh; do bash -n "$S/$file"; done
for arm in H C F; do for seed in 42 1 2; do
    printf 'burden-s282-%s-s%s  (6k → 20k)\n' "$(echo "$arm" | tr A-Z a-z)" "$seed"
done; done
if [ "${DRY:-0}" = 1 ]; then echo "Local dry run passes; no remote connection"; exit 0; fi

remote() { ssh -o BatchMode=yes "$HOST" "$@"; }
digest() { "$PY" -c 'from pathlib import Path; import hashlib,sys; print(hashlib.sha256(Path(sys.argv[1]).read_bytes()).hexdigest())' "$1"; }
same() {
    test "$(digest "$1")" = "$(remote "sha256sum $2" | cut -d' ' -f1)" ||
        { echo "Mismatch: $2"; exit 1; }
}
# Reuse exactly the measured scorer and reference helpers; do not overwrite any old stage.
for spec in stage274/score274.py stage260/seeds260.py stage222/memorisation.py stage222/seed_stability.py \
            stage251/score251.py stage228/export228.py stage228/warm.py stage267/warm.py; do
    same "$D/causal/$spec" "$R/$spec"
done
same "$D/reference/flags.txt" "$R/reference/flags.txt"
same "$D/code_audit.py" "$R/code_audit.py"
test "$(remote "sha256sum $R/stage90/adni_width.py" | cut -c1-12)" = 04369a9e05ec
for file in adni_anchors added_value code_to_code biomarker_graph leftover_tests more_labels adni_confounding \
            name_content own_parts shared_measures adni_audit nuisance diagnosis new_labels both_views swap_tests \
            verify width recross edge retrain; do
    same "$D/causal/stage187/$file.py" "$R/stage187/$file.py"
done
same "$D/causal/stage187/measure_names.json" "$R/stage187/measure_names.json"
remote "test ! -e $R/stage282 && test ! -e $R/adni/stage282"
base=adni_n4_96_codebatch_predict0_c512_20k_j3_aeenc_scanonly
need="stage105/anchors.csv stage138/freesurfer.csv bank_n4_64/manifest.csv"
for split in train val test; do
    need="$need bank_n4_96/${split}_t1.npy bank_n4_96/${split}_flair.npy bank_n4_96/${split}_ids.npy"
done
for seed in 42 1 2; do
    name=${base}_s$seed
    need="$need runs/$name/model_06000.pt runs/$name/report.json stage175/ae96_u512_s$seed/trained.npz"
    for step in 6 10 20; do need="$need stage272/exports_ckpt/${name}_step${step}k.npz"; done
    for arm in H C F; do remote "test ! -e $R/adni/runs/stage282_${arm}_s$seed"; done
done
missing=$(remote "cd $R/adni && for f in $need; do test -s \$f || echo \$f; done")
test -z "$missing" || { echo "Missing cluster inputs: $missing"; exit 1; }
jobs=$(remote "runai training standard list --project nglazman 2>&1")
if grep -qiE 'authentication failed|token has expired|runai login|burden-s282-' <<< "$jobs"; then
    echo "Run:ai login or stage 282 name conflict"; exit 1
fi
remote "mkdir $R/stage282 $R/adni/stage282 && mkdir -p $R/adni/stage282/logs $R/adni/logs"
for file in warm.py freeze282.py job_train.sh job_score.sh score282.py; do
    scp -q -o BatchMode=yes "$S/$file" "$HOST:$R/stage282/$file"
    same "$S/$file" "$R/stage282/$file"
done
EXCLUDE="--exclude-node dgxa100-a --exclude-node dgxa100-b --exclude-node dgxa100-c --exclude-node dgxa100-d --exclude-node h1 --exclude-node h2 --exclude-node h3"
for arm in H C F; do for seed in 42 1 2; do
    job=burden-s282-$(echo "$arm" | tr A-Z a-z)-s$seed
    command="cd $REPO && bash $D/stage282/job_train.sh $arm $seed > $D/adni/stage282/logs/job_${arm}_s$seed.log 2>&1"
    remote "runai training standard submit $job --project nglazman \
        --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm $EXCLUDE \
        --gpu-devices-request 1 --cpu-core-request 8 --cpu-core-limit 16 \
        --cpu-memory-request 64G --cpu-memory-limit 128G \
        --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"$command\""
done; done
nohup env HOST="$HOST" PY="$PY" bash "$S/wait_s282.sh" </dev/null > "$S/wait.log" 2>&1 &
echo $! > "$S/wait.pid"
echo "Nine branches submitted; watcher PID $(cat "$S/wait.pid")"
