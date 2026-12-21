#!/bin/bash
# Stage 290 submission (rules in causal/stage290/NOTES.md, written 21 Dec 12:37 before any export). On the user's
# "Read early stopping" (21 Dec). Checks everything first, copies score290.py and job_s290.sh into the checkout's
# stage290/ (checksums checked), submits one CPU job (burden-s290: multiview-crl image, 24-32 cores, not on h1-h3) and
# starts wait_s290.sh, which copies back the aggregates and reads the rules.
#   DRY=1 bash out/burden_feasibility_20261102/causal/stage290/submit_s290.sh      # checks only
# Stage 272's submit_s272.sh and stage 276's submit scripts, adapted.
set -euo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
HOST=${HOST:-aicheadnode}
REPO=/nfs/home/nglazman/crl-2/multiview-crl
R=$REPO/$D
S=$D/causal/stage290
PY=${PY:-$HOME/miniconda3/envs/monai_env/bin/python}
EXCLUDE="--exclude-node h1 --exclude-node h2 --exclude-node h3"
run() { if [ "${DRY:-0}" = 1 ]; then echo "+ $*"; else "$@"; fi; }
remote() { ssh -o BatchMode=yes "$HOST" "$@"; }
same() { # LOCAL REMOTE
    local here there
    here=$(sha256sum "$1" | cut -c1-64)
    there=$(remote "sha256sum $2" | cut -c1-64)
    [ "$here" = "$there" ] || { echo "$2 is not the PC's $1 (${there:0:12} vs ${here:0:12})"; exit 1; }
}
(cd $S && PYTHONPATH=.:../stage260:../stage222:../stage251:../..:../../../.. OMP_NUM_THREADS=4 PYTHONWARNINGS=ignore \
    "$PY" -m unittest -q test_score290 > /dev/null 2>&1) || { echo "stage 290's tests fail"; exit 1; }
echo "the tests pass on the PC"
SCORE=$(sha256sum $S/score290.py | cut -c1-12)
grep -q "^SCORE_SHA=$SCORE$" $S/job_s290.sh || { echo "job_s290.sh does not name score290.py $SCORE"; exit 1; }
[ "$(remote "sha256sum $R/stage276/warm.py" | cut -c1-12)" = 7722db0a2a5e ] || { echo "stage276/warm.py changed"; exit 1; }
[ "$(remote "sha256sum $R/stage276/export276.py" | cut -c1-12)" = 1e1537ea7743 ] || { echo "export276.py changed"; exit 1; }
same "$D/causal/stage276/warm.py" "$R/stage276/warm.py"
same "$D/causal/stage276/export276.py" "$R/stage276/export276.py"
[ "$(remote "sha256sum $R/stage90/adni_width.py" | cut -c1-12)" = 04369a9e05ec ] || { echo "adni_width.py changed"; exit 1; }
[ "$(remote "sha256sum $R/stage260/seeds260.py" | cut -c1-12)" = 480c0515735c ] || { echo "stage260/seeds260.py changed"; exit 1; }
[ "$(remote "sha256sum $R/stage222/memorisation.py" | cut -c1-12)" = ae0cecd5ed06 ] || { echo "memorisation.py changed"; exit 1; }
[ "$(remote "sha256sum $R/stage222/seed_stability.py" | cut -c1-12)" = daf32adad324 ] || { echo "seed_stability.py changed"; exit 1; }
[ "$(remote "sha256sum $R/stage251/score251.py" | cut -c1-12)" = ed7f0c2d2c2e ] || { echo "stage251/score251.py changed"; exit 1; }
remote "test ! -e $R/stage90/warm.py" || { echo "stage90/warm.py exists: the export would import it, not the copy"; exit 1; }
same "$D/reference/flags.txt" "$R/reference/flags.txt"
same "$D/code_audit.py" "$R/code_audit.py"
for f in adni_anchors added_value code_to_code biomarker_graph leftover_tests more_labels adni_confounding name_content \
    own_parts shared_measures adni_audit nuisance diagnosis new_labels both_views swap_tests verify width recross edge \
    retrain; do
    same "$D/causal/stage187/$f.py" "$R/stage187/$f.py"
done
same "$D/causal/stage187/measure_names.json" "$R/stage187/measure_names.json"
echo "the export, adni_width.py, the measures, code_audit.py and stage187/ are the expected ones"
need="stage105/anchors.csv stage138/freesurfer.csv bank_n4_64/manifest.csv"
for b in bank_n4_96 bank_n4_192; do
    for split in train val test; do need="$need $b/${split}_t1.npy $b/${split}_flair.npy $b/${split}_ids.npy"; done
done
for s in 42 1 2; do
    need="$need stage267/exports/adni_n4_96_codebatch_predict0_c512_20k_j3_aeenc_scanonly_s$s.npz"
    need="$need stage272/curves/R_s$s.json logs/adni_n4_96_codebatch_predict0_c512_20k_j3_aeenc_scanonly_s$s.log"
    for b in adni_n4_96_codebatch_predict0_c512_48k_j3_aeenc_scanonly_amigo adni_n4_192_codebatch_predict0_c512_20k_j3_aeenc5_scanonly \
        adni_n4_192_codebatch_predict0_c512_48k_j3_aeenc5_scanonly_amigo; do
        need="$need runs/${b}_s$s/report.json logs/${b}_s$s.log"
    done
    for k in 20k 48k; do
        need="$need stage276/exports/adni_n4_96_codebatch_predict0_c512_48k_j3_aeenc_scanonly_amigo_s${s}_step$k.npz"
        need="$need stage276/exports/adni_n4_192_codebatch_predict0_c512_48k_j3_aeenc5_scanonly_amigo_s${s}_step$k.npz"
    done
    need="$need stage276/exports/adni_n4_192_codebatch_predict0_c512_20k_j3_aeenc5_scanonly_s${s}_step20k.npz"
done
need="$need stage272/exports_ckpt/adni_n4_96_codebatch_predict0_c512_20k_j3_aeenc_scanonly_s42_step8k.npz"
need="$need stage272/exports_ckpt/adni_n4_96_codebatch_predict0_c512_20k_j3_aeenc_scanonly_s1_step16k.npz"
need="$need stage272/exports_ckpt/adni_n4_96_codebatch_predict0_c512_20k_j3_aeenc_scanonly_s2_step8k.npz"
missing=$(remote "cd $R/adni && for f in $need; do test -e \$f || echo \$f; done")
[ -z "$missing" ] || { echo "missing on the cluster: $missing"; exit 1; }
for b in adni_n4_96_codebatch_predict0_c512_48k_j3_aeenc_scanonly_amigo adni_n4_192_codebatch_predict0_c512_48k_j3_aeenc5_scanonly_amigo; do
    for s in 42 1 2; do
        n=$(remote "ls $R/adni/runs/${b}_s$s/model_*.pt | wc -l")
        [ "$n" = 24 ] || { echo "${b}_s$s has $n checkpoints, not 24"; exit 1; }
    done
done
for s in 42 1 2; do
    n=$(remote "ls $R/adni/runs/adni_n4_192_codebatch_predict0_c512_20k_j3_aeenc5_scanonly_s$s/model_*.pt | wc -l")
    [ "$n" = 10 ] || { echo "R1 seed $s has $n checkpoints, not 10"; exit 1; }
done
remote "test ! -e $R/adni/stage290 && test ! -e $R/stage290" || { echo "adni/stage290 or stage290/ already exists"; exit 1; }
echo "inputs and every checkpoint are on the cluster; no stage 290 folder exists"
jobs=$(remote "runai training standard list --project nglazman 2>&1") || { echo "runai cannot list jobs: $jobs"; exit 1; }
if grep -qiE 'authentication failed|token has expired|runai login' <<< "$jobs"; then echo "runai is not logged in"; exit 1; fi
if grep -qE "burden-s290" <<< "$jobs"; then echo "a burden-s290 job already exists"; exit 1; fi
echo "checks passed"
run remote "mkdir $R/stage290 && mkdir -p $R/adni/stage290/logs"
for f in score290.py job_s290.sh; do
    run scp -q -o BatchMode=yes "$S/$f" "$HOST:$R/stage290/$f"
    if [ "${DRY:-0}" != 1 ]; then same "$S/$f" "$R/stage290/$f"; fi
done
[ "${DRY:-0}" = 1 ] || echo "score290.py and job_s290.sh copied"
cmd="cd $REPO && bash $D/stage290/job_s290.sh >> $D/adni/stage290/logs/job.log 2>&1"
run remote "runai training standard submit burden-s290 --project nglazman --image aicregistry:5000/nglazman:multiview-crl \
    --run-as-user --large-shm $EXCLUDE --cpu-core-request 24 --cpu-core-limit 32 --cpu-memory-request 64G \
    --cpu-memory-limit 128G --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"$cmd\""
if [ "${DRY:-0}" != 1 ]; then
    nohup bash "$S/wait_s290.sh" </dev/null > "$S/wait.log" 2>&1 &
    echo $! > "$S/wait.pid"
    echo "submitted burden-s290; wait_s290.sh (PID $(cat "$S/wait.pid")) is watching (log $S/wait.log)"
fi
