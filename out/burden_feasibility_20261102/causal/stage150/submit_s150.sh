#!/bin/bash
# Stage 150: submit the 2 mm TwoNN width sweep (rules in HANDOFF section 6). Run on the PC after the design and tests
# are reviewed. DRY=1 runs the checks and prints the copy/submit commands without changing the cluster.
set -euo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
S=$D/causal/stage150
HOST=${HOST:-aicheadnode}
REPO=/nfs/home/nglazman/crl-2/multiview-crl
R=$REPO/$D
A=$R/adni
WIDTHS="16 32 64 128 512 1024"
SEEDS="42 1 2"
WARM_SHA=69506dc923872e8d2d40646a5eb041ed1a19ff5a1449106d24663c2f247743cd
WIDTH_SHA=04369a9e05ec
PY=${PY:-$HOME/miniconda3/envs/monai_env/bin/python}
run() { if [ "${DRY:-0}" = 1 ]; then echo "+ $*"; else "$@"; fi; }
remote() { ssh -o BatchMode=yes "$HOST" "$@"; }
same() {
    local here there
    here=$(sha256sum "$1" | cut -c1-64)
    there=$(remote "sha256sum $2" | cut -c1-64)
    [ "$here" = "$there" ] || { echo "$2 differs (${there:0:12} vs ${here:0:12})"; exit 1; }
    echo "$(basename "$1") matches (${here:0:12})"
}

test -x "$PY" || { echo "Python environment not found: $PY"; exit 1; }
"$PY" -m unittest "$S/test_stage150.py"
"$PY" "$S/analyze_s150.py" --check-references
test ! -e "$S/out" || { echo "$S/out already exists; refusing to overwrite"; exit 1; }

if ! jobs=$(remote "runai training standard list --project nglazman 2>&1"); then
    echo "runai cannot list jobs on $HOST (check the cluster login)"
    exit 1
fi
if grep -qiE 'authentication failed|token has expired|runai login' <<< "$jobs"; then
    echo "runai is not logged in on $HOST: $jobs"
    exit 1
fi
for units in $WIDTHS; do
    for seed in $SEEDS; do
        name="burden-s150-c${units}-s${seed}"
        if grep -q "$name" <<< "$jobs"; then echo "$name already exists"; exit 1; fi
        run_name="adni_n4_96_codebatch_predict1_c${units}_20k_j3_s${seed}"
        remote "test ! -e $A/runs/$run_name && test ! -e $A/logs/$run_name.log" \
            || { echo "2 mm run or log already exists: $run_name"; exit 1; }
    done
done
remote "test ! -e $A/stage150" || { echo "$A/stage150 already exists"; exit 1; }
remote "test ! -e $R/stage150" || { echo "$R/stage150 already exists"; exit 1; }
remote "grep -q 'RESIDUAL DONE' $A/bank_n4_96.residual.log && test -f $A/bank_n4_96/train_t1_res.npy \
    && test -f $A/bank_n4_96/train_flair_res.npy && test -f $A/bank_n4_96/train_ids.npy" \
    || { echo "the 2 mm bank or its residuals are missing"; exit 1; }
for split in train val test; do
    for key in t1 flair; do
        remote "test -f $A/bank_n4_96/${split}_${key}.npy && test -f $A/bank_n4_96/${split}_${key}_res.npy"
    done
    remote "test -f $A/bank_n4_96/${split}_ids.npy"
done
for units in 16 32 64 128 512; do
    p=adni_codebatch_predict1_c${units}_20k
    for seed in $SEEDS; do
        remote "test -f $A/runs/${p}_s$seed/model.pt && test -f $A/runs/${p}_s$seed/report.json" \
            || { echo "missing matched 3 mm reference: ${p}_s$seed"; exit 1; }
    done
done
for flag in --real --code-batches --code-neighbours --content-units --predict-weight --t1key --residual; do
    remote "grep -q -- '\"$flag\"' $R/warm.py" || { echo "the cluster's warm.py lacks $flag"; exit 1; }
done
warm=$(remote "sha256sum $R/warm.py" | cut -c1-64)
[ "$warm" = "$WARM_SHA" ] || { echo "cluster warm.py differs from stage 131's ($warm)"; exit 1; }
width=$(remote "sha256sum $R/stage90/adni_width.py" | cut -c1-12)
[ "$width" = "$WIDTH_SHA" ] || { echo "cluster adni_width.py is $width, expected $WIDTH_SHA"; exit 1; }
same "$S/../stage109/adni_twonn.py" "$R/stage109/adni_twonn.py"
same "$S/../stage107/adni_purepy.py" "$R/stage107/adni_purepy.py"
remote "test -f $A/bank_n4_64/manifest.csv && test -f $A/stage105/anchors.csv" \
    || { echo "missing matched-subject manifest or stage 105 anchors"; exit 1; }
echo "read-only checks passed; 18 one-seed jobs; 1024 units is 2 mm only"

run remote "mkdir -p $R/stage150 $A/logs"
run scp -q -o BatchMode=yes "$S/job_s150.sh" "$HOST:$R/stage150/job_s150.sh"
if [ "${DRY:-0}" != 1 ]; then same "$S/job_s150.sh" "$R/stage150/job_s150.sh"; fi
for units in $WIDTHS; do
    for seed in $SEEDS; do
        name="burden-s150-c${units}-s${seed}"
        cmd="cd $REPO && bash $D/stage150/job_s150.sh $units $seed > $A/logs/stage150_c${units}_s${seed}.log 2>&1"
        run remote "runai training standard submit $name --project nglazman \
            --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm --node-type A100 \
            --gpu-devices-request 1 --cpu-core-request 16 --cpu-core-limit 32 \
            --cpu-memory-request 64G --cpu-memory-limit 128G \
            --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"$cmd\""
    done
done
if [ "${DRY:-0}" != 1 ]; then
    for units in $WIDTHS; do
        for seed in $SEEDS; do
            name="burden-s150-c${units}-s${seed}"
            remote "runai training standard describe $name --project nglazman >/dev/null 2>&1" \
                || { echo "submitted job not visible: $name"; exit 1; }
        done
    done
    echo "all 18 jobs are confirmed. When finished, run: bash $S/wait_s150.sh"
fi
