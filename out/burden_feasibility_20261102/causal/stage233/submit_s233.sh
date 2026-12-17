#!/bin/bash
# Stage 233 submission (rules in causal/stage233/NOTES.md, written 16 Dec before any run). Only after the user's OK.
# Checks everything first, copies the trainer copy, export, job scripts and scoring code into the checkout's stage233/
# and the drawn half into adni/stage233/ (checksums checked), submits three V100 jobs (burden-s233-h-s{42,1,2}; the four
# A100 nodes are excluded, as stages 205, 206, 220, 222 and 228) and starts wait_s233.sh, which submits the scoring job
# and reads the rules.
#   DRY=1 bash out/burden_feasibility_20261102/causal/stage233/submit_s233.sh      # checks only, prints what it would do
# Stage 228's submit_s228.sh, adapted.
set -euo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
HOST=${HOST:-aicheadnode}
REPO=/nfs/home/nglazman/crl-2/multiview-crl
R=$REPO/$D
S=$D/causal/stage233
PY=${PY:-$HOME/miniconda3/envs/monai_env/bin/python}
HALF_SHA=8ff525932d5d38727095101c18509e016bb883224bf24cd68fbb45cdc079eec3
A100="--exclude-node dgxa100-a --exclude-node dgxa100-b --exclude-node dgxa100-c --exclude-node dgxa100-d"
run() { if [ "${DRY:-0}" = 1 ]; then echo "+ $*"; else "$@"; fi; }
remote() { ssh -o BatchMode=yes "$HOST" "$@"; }
same() { # LOCAL REMOTE
    local here there
    here=$(sha256sum "$1" | cut -c1-64)
    there=$(remote "sha256sum $2" | cut -c1-64)
    [ "$here" = "$there" ] || { echo "$2 is not the PC's $1 (${there:0:12} vs ${here:0:12})"; exit 1; }
}
PYTHONPATH=$S:$D/causal/stage187:$D:out/regional_pilot_20261028/shim:. OMP_NUM_THREADS=2 PYTHONWARNINGS=ignore \
    "$PY" -m unittest -q "$S/test_score233.py" > /dev/null 2>&1 || { echo "stage 233's test_score233.py fails"; exit 1; }
echo "the tests pass on the PC"
copy=$(sha256sum $S/warm.py | cut -c1-12)
grep -q "^copy $copy stage 220's copy f7e9b6412679" $S/check_copy.txt \
    && grep -q "^CHECK COPY PASSES" $S/check_copy.txt || { echo "check_copy.txt does not pass for this copy ($copy)"; exit 1; }
grep -q "^EXPORT PATH PASSES" $S/check_export.txt || { echo "check_export.txt does not pass"; exit 1; }
echo "check_copy.txt passes for warm.py $copy; check_export.txt passes"
[ "$(sha256sum $S/half_rows.npy | cut -c1-64)" = $HALF_SHA ] || { echo "half_rows.npy is not the drawn half"; exit 1; }
[ "$(sha256sum $S/batches.py | cut -c1-12)" = 101e156ede24 ] || { echo "batches.py is not stage 189's"; exit 1; }
[ "$(sha256sum $S/memorisation.py | cut -c1-12)" = ae0cecd5ed06 ] || { echo "memorisation.py is not stage 188's"; exit 1; }
[ "$(sha256sum $S/seed_stability.py | cut -c1-12)" = daf32adad324 ] || { echo "seed_stability.py is not stage 184's"; exit 1; }
[ "$(sha256sum $S/recon_check.py | cut -c1-12)" = f96c11f2fbc5 ] || { echo "recon_check.py is not stage 219's"; exit 1; }
[ "$(remote "sha256sum $R/stage90/adni_width.py" | cut -c1-12)" = 04369a9e05ec ] || { echo "adni_width.py changed"; exit 1; }
[ "$(remote "sha256sum $R/stage220/warm.py" | cut -c1-12)" = f7e9b6412679 ] || { echo "stage220/warm.py changed"; exit 1; }
[ "$(remote "sha256sum $R/stage220/export220.py" | cut -c1-12)" = 7f976c768cfd ] || { echo "stage220/export220.py changed"; exit 1; }
remote "test ! -e $R/stage90/warm.py" || { echo "stage90/warm.py exists: the export would import it, not the copy"; exit 1; }
remote "test -f $R/reference/flags.txt" || { echo "reference/flags.txt is missing: the trainer copy reads it"; exit 1; }
same "$D/code_audit.py" "$R/code_audit.py"
for f in adni_anchors added_value code_to_code biomarker_graph leftover_tests more_labels adni_confounding name_content \
    own_parts shared_measures adni_audit nuisance diagnosis new_labels both_views swap_tests verify width recross edge \
    retrain; do
    same "$D/causal/stage187/$f.py" "$R/stage187/$f.py"
done
same "$D/causal/stage187/measure_names.json" "$R/stage187/measure_names.json"
echo "the cluster's adni_width.py, stage 220's copy and export, code_audit.py and stage187/ modules are the expected ones"
need="bank_n4_96/train_t1.npy bank_n4_96/train_ids.npy bank_n4_96/manifest.csv stage105/anchors.csv"
need="$need stage138/freesurfer.csv bank_n4_64/manifest.csv"
for s in 42 1 2; do
    need="$need stage131/exports/adni_n4_96_codebatch_predict1_c20_20k_j3_s$s.npz"
    need="$need logs/adni_n4_96_codebatch_predict1_c20_20k_j3_s$s.log"
    need="$need stage220/exports/adni_n4_96_codebatch_predict1_c20_20k_j3_v100_s$s.npz"
    need="$need logs/adni_n4_96_codebatch_predict1_c20_20k_j3_v100_s$s.log"
    need="$need runs/adni_n4_96_codebatch_predict1_c20_20k_j3_v100_s$s/report.json"
    need="$need runs/adni_n4_96_codebatch_predict1_c20_20k_j3_v100_s$s/model_10000.pt"
done
missing=$(remote "cd $R/adni && for f in $need; do test -e \$f || echo \$f; done")
[ -z "$missing" ] || { echo "missing on the cluster: $missing"; exit 1; }
n_train=$(remote "awk -F, 'NR==1{for(i=1;i<=NF;i++)h[\$i]=i; next} \$h[\"split\"]==\"train\" && \$h[\"excluded\"]==0' \
    $R/adni/bank_n4_96/manifest.csv | wc -l")
[ "$n_train" = 1121 ] || { echo "bank_n4_96's manifest lists $n_train training subjects, not 1,121"; exit 1; }
for s in 42 1 2; do
    name=adni_n4_96_codebatch_predict1_c20_20k_j3_half_s$s
    remote "test ! -e $R/adni/runs/$name && test ! -e $R/adni/logs/$name.log" || { echo "$name exists"; exit 1; }
done
remote "test ! -e $R/adni/stage233 && test ! -e $R/stage233" || { echo "adni/stage233 or stage233/ already exists"; exit 1; }
echo "inputs are on the cluster (1,121 training subjects; CV's step-10,000 checkpoints kept); no stage 233 run exists"
jobs=$(remote "runai training standard list --project nglazman 2>&1") || { echo "runai cannot list jobs: $jobs"; exit 1; }
if grep -qiE 'authentication failed|token has expired|runai login' <<< "$jobs"; then echo "runai is not logged in"; exit 1; fi
if grep -qE "burden-s233-" <<< "$jobs"; then echo "a burden-s233 job already exists"; exit 1; fi
echo "checks passed"
run remote "mkdir -p $R/stage233 $R/adni/stage233 $R/adni/logs"
for f in warm.py export233.py job_train.sh job_s233_score.sh score233.py batches.py memorisation.py seed_stability.py \
    recon_check.py; do
    run scp -q -o BatchMode=yes "$S/$f" "$HOST:$R/stage233/$f"
    if [ "${DRY:-0}" != 1 ]; then same "$S/$f" "$R/stage233/$f"; fi
done
run scp -q -o BatchMode=yes "$S/half_rows.npy" "$HOST:$R/adni/stage233/half_rows.npy"
if [ "${DRY:-0}" != 1 ]; then same "$S/half_rows.npy" "$R/adni/stage233/half_rows.npy"; fi
[ "${DRY:-0}" = 1 ] || echo "the trainer copy, export, job scripts, scoring code and the half copied"
submit() { # NAME SEED
    local cmd="cd $REPO && bash $D/stage233/job_train.sh $2 > $D/adni/logs/stage233_H_s$2.log 2>&1"
    run remote "runai training standard submit $1 --project nglazman \
        --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm $A100 \
        --gpu-devices-request 1 --cpu-core-request 16 --cpu-core-limit 32 \
        --cpu-memory-request 64G --cpu-memory-limit 128G \
        --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"$cmd\""
}
for s in 42 1 2; do submit "burden-s233-h-s$s" "$s"; done
if [ "${DRY:-0}" != 1 ]; then
    nohup bash "$S/wait_s233.sh" > "$S/wait.log" 2>&1 &
    echo $! > "$S/wait.pid"
    echo "submitted the three training jobs; wait_s233.sh (PID $(cat "$S/wait.pid")) is watching (log $S/wait.log)"
fi
