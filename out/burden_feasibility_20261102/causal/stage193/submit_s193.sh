#!/bin/bash
# Stage 193's four A100 export jobs (rules in causal/stage193/NOTES.md; the user said "Let's do 1 and 2", 12 Dec). Run on
# the PC. Read-only checks first: stage 193's tests pass on the PC; the cluster's stage187/ modules are the PC's
# (sha256) and its warm.py and stage90/adni_width.py are stage 189's; every checkpoint, report.json, stage 189 export and
# training log exists; the references and the FreeSurfer tables exist; no adni/stage193 or stage193/ yet; a working runai
# login and no burden-s193 job. Then it copies curve.py and the job scripts into the checkout's untracked stage193/
# (checksums checked), submits burden-s193-export-{u42,u1,u2,r42}, and starts wait_s193.sh (PID in wait.pid), which
# submits the CPU scoring job, burden-s193-score, once all four exports are done. DRY=1 only checks.
set -euo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
HOST=${HOST:-aicheadnode}
REPO=/nfs/home/nglazman/crl-2/multiview-crl
R=$REPO/$D
S=$D/causal/stage193
PY=${PY:-$HOME/miniconda3/envs/monai_env/bin/python}
run() { if [ "${DRY:-0}" = 1 ]; then echo "+ $*"; else "$@"; fi; }
remote() { ssh -o BatchMode=yes "$HOST" "$@"; }
same() { # LOCAL REMOTE
    local here there
    here=$(sha256sum "$1" | cut -c1-64)
    there=$(remote "sha256sum $2" | cut -c1-64)
    [ "$here" = "$there" ] || { echo "$2 is not the PC's $1 (${there:0:12} vs ${here:0:12})"; exit 1; }
}
PYTHONPATH=$S:$D/causal/stage187:$D:out/regional_pilot_20261028/shim:. OMP_NUM_THREADS=2 PYTHONWARNINGS=ignore \
    "$PY" -m unittest -q "$S/test_curve.py" > /dev/null 2>&1 || { echo "stage 193's tests fail on the PC"; exit 1; }
echo "the tests pass on the PC"
for f in adni_anchors added_value code_to_code biomarker_graph leftover_tests more_labels adni_confounding name_content \
    own_parts shared_measures adni_audit nuisance diagnosis new_labels both_views swap_tests verify width recross edge \
    memorisation retrain; do
    same "$D/causal/stage187/$f.py" "$R/stage187/$f.py"
done
same "$D/causal/stage187/measure_names.json" "$R/stage187/measure_names.json"
echo "the cluster's stage187/ modules are the PC's"
[ "$(remote "sha256sum $R/warm.py" | cut -c1-12)" = 69506dc92387 ] || { echo "the cluster's warm.py changed"; exit 1; }
[ "$(remote "sha256sum $R/stage90/adni_width.py" | cut -c1-12)" = 04369a9e05ec ] || { echo "adni_width.py changed"; exit 1; }
RUNS="adni_n4_96_uniform_predict1_c20_20k_j3_s42 adni_n4_96_uniform_predict1_c20_20k_j3_s1
    adni_n4_96_uniform_predict1_c20_20k_j3_s2 adni_n4_96_codebatch_predict1_c20_20k_j3_r189_s42"
need="stage105/anchors.csv stage138/freesurfer.csv bank_n4_64/manifest.csv"
for run in $RUNS; do
    need="$need runs/$run/report.json stage189/exports/$run.npz logs/$run.log"
    for step in 02000 04000 06000 08000 10000 12000 14000 16000 18000 20000; do need="$need runs/$run/model_$step.pt"; done
done
for s in 42 1 2; do
    need="$need stage131/exports/adni_n4_96_codebatch_predict1_c20_20k_j3_s$s.npz stage157/ae96_u20_s$s/trained.npz"
done
for key in t1 flair; do
    need="$need bank_n4_96/basis_$key.npz"
    for split in train val test; do need="$need bank_n4_96/${split}_$key.npy"; done
done
for split in train val test; do need="$need bank_n4_96/${split}_ids.npy"; done
missing=$(remote "cd $R/adni && for f in $need; do test -e \$f || echo \$f; done")
[ -z "$missing" ] || { echo "missing on the cluster: $missing"; exit 1; }
echo "inputs are on the cluster (40 checkpoints, 4 runs' reports, exports and logs, the references)"
remote "test ! -e $R/adni/stage193 && test ! -e $R/stage193" || { echo "adni/stage193 or stage193/ already exists"; exit 1; }
jobs=$(remote "runai training standard list --project nglazman 2>&1") || { echo "runai cannot list jobs: $jobs"; exit 1; }
if grep -qiE 'authentication failed|token has expired|runai login' <<< "$jobs"; then echo "runai is not logged in"; exit 1; fi
if grep -q "burden-s193-" <<< "$jobs"; then echo "a burden-s193 job already exists"; exit 1; fi
echo "checks passed"
run remote "mkdir -p $R/stage193 $R/adni/logs"
for f in curve.py job_s193_export.sh job_s193_score.sh; do
    run scp -q -o BatchMode=yes "$S/$f" "$HOST:$R/stage193/$f"
    if [ "${DRY:-0}" != 1 ]; then same "$S/$f" "$R/stage193/$f"; fi
done
[ "${DRY:-0}" = 1 ] || echo "curve.py and the job scripts copied"
submit() { # NAME RUN
    local cmd="cd $REPO && bash $D/stage193/job_s193_export.sh $2 > $D/adni/logs/stage193_export_$2.log 2>&1"
    run remote "runai training standard submit $1 --project nglazman \
        --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm --node-type A100 \
        --gpu-devices-request 1 --cpu-core-request 16 --cpu-core-limit 32 \
        --cpu-memory-request 64G --cpu-memory-limit 128G \
        --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"$cmd\""
}
submit burden-s193-export-u42 adni_n4_96_uniform_predict1_c20_20k_j3_s42
submit burden-s193-export-u1 adni_n4_96_uniform_predict1_c20_20k_j3_s1
submit burden-s193-export-u2 adni_n4_96_uniform_predict1_c20_20k_j3_s2
submit burden-s193-export-r42 adni_n4_96_codebatch_predict1_c20_20k_j3_r189_s42
if [ "${DRY:-0}" != 1 ]; then
    nohup bash "$S/wait_s193.sh" > "$S/wait.log" 2>&1 &
    echo $! > "$S/wait.pid"
    echo "submitted the four stage 193 export jobs; wait_s193.sh (PID $(cat "$S/wait.pid")) is watching (log $S/wait.log)"
fi
