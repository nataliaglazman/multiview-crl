#!/bin/bash
# Stage 156's CPU-only job (rules in HANDOFF section 6, written 8 Dec about 09:45 and part D about 10:40, before any
# result). The user said "and then run all of it" (8 Dec). Run on the PC after parity passes (run_pc.sh calls it).
# Nothing per subject is copied: the job reads the exports, the bank, the autoencoder and the tables where they are on
# the cluster; only the population crop masks (crops_anat.npz, an aggregate) go there. Read-only checks first: the
# pinned modules, parity passed, every input on the cluster, no adni/stage156 or stage156/ yet, a working runai login
# and no job of this name. Then it copies the code (checksums checked), submits burden-s156 and starts wait_s156.sh.
# DRY=1 makes the checks and only prints the copies and the submission.
set -euo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
HOST=${HOST:-aicheadnode}
REPO=/nfs/home/nglazman/crl-2/multiview-crl
R=$REPO/$D
JOB=burden-s156
S=$D/causal/stage156
FILES="region_adni.py slots.py crop_gate.py factor_map.py region_map.py read_map.py adni_anchors.py shared_measures.py
name_content.py more_labels.py added_value.py biomarker_graph.py adni_audit.py code_to_code.py own_parts.py
adni_confounding.py nuisance.py measure_names.json crops_anat.npz crops.json job_s156.sh"
run() { if [ "${DRY:-0}" = 1 ]; then echo "+ $*"; else "$@"; fi; }
remote() { ssh -o BatchMode=yes "$HOST" "$@"; }
same() { # LOCAL REMOTE
    local here there
    here=$(sha256sum "$1" | cut -c1-64)
    there=$(remote "sha256sum $2" | cut -c1-64)
    [ "$here" = "$there" ] || { echo "$2 is not the PC's $1 (${there:0:12} vs ${here:0:12})"; exit 1; }
    echo "$(basename "$2") matches (${here:0:12})"
}
for pair in crop_gate.py:stage137 factor_map.py:stage145 region_map.py:stage145 read_map.py:stage149 \
    adni_anchors.py:stage154 shared_measures.py:stage154 name_content.py:stage154 more_labels.py:stage154 \
    added_value.py:stage154 biomarker_graph.py:stage154 adni_audit.py:stage154 code_to_code.py:stage154 \
    own_parts.py:stage154 adni_confounding.py:stage154 nuisance.py:stage154; do
    IFS=: read -r f src <<< "$pair"
    [ "$(sha256sum "$S/$f" | cut -c1-64)" = "$(sha256sum "$D/causal/$src/$f" | cut -c1-64)" ] \
        || { echo "$f is not $src's copy"; exit 1; }
done
grep -q "^parity: passes" "$S/parity/parity.txt" 2> /dev/null || { echo "parity has not passed: nothing is submitted"; exit 1; }
echo "the pinned modules match; parity passed"
need="stage105/anchors.csv stage138/freesurfer.csv bank_n4_96/manifest.csv stage112b/demographics.csv"
need="$need stage112b/apoe.csv stage115/upenn_plasma.csv stage115/mmse.csv stage146/tables"
need="$need stage144/ae96/trained.npz stage144/ae96/untrained.npz"
for seed in 42 1 2; do
    need="$need stage131/exports/adni_n4_96_codebatch_predict1_c20_20k_j3_s$seed.npz"
    need="$need runs/adni_n4_96_codebatch_predict1_c20_20k_j3_s$seed"
done
for key in t1 flair; do
    need="$need bank_n4_96/basis_$key.npz"
    for split in train val test; do need="$need bank_n4_96/${split}_$key.npy"; done
done
for split in train val test; do need="$need bank_n4_96/${split}_ids.npy"; done
for f in $need; do remote "test -e $R/adni/$f" || { echo "missing on the cluster: adni/$f"; exit 1; }; done
for f in warm.py code_audit.py residual.py stage90/panel_check.py; do
    remote "test -f $R/$f" || { echo "missing on the cluster: $f"; exit 1; }
done
remote "test ! -e $R/adni/stage156 && test ! -e $R/stage156" || { echo "adni/stage156 or stage156/ already exists"; exit 1; }
echo "inputs are on the cluster"
jobs=$(remote "runai training standard list --project nglazman 2>&1") \
    || { echo "runai cannot list jobs (log in again on $HOST with runai login): $jobs"; exit 1; }
if grep -qiE 'authentication failed|token has expired|runai login' <<< "$jobs"; then echo "runai is not logged in: $jobs"; exit 1; fi
if grep -q "$JOB " <<< "$jobs"; then echo "a job named $JOB already exists"; exit 1; fi
echo "checks passed"
run remote "mkdir -p $R/stage156 $R/adni/stage156 $R/adni/logs"
for f in $FILES; do
    run scp -q -o BatchMode=yes "$S/$f" "$HOST:$R/stage156/$f"
    if [ "${DRY:-0}" != 1 ]; then same "$S/$f" "$R/stage156/$f"; fi
done
cmd="cd $REPO && bash $D/stage156/job_s156.sh > $D/adni/logs/stage156.log 2>&1"
run remote "runai training standard submit $JOB --project nglazman \
    --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm \
    --cpu-core-request 16 --cpu-core-limit 32 --cpu-memory-request 64G --cpu-memory-limit 128G \
    --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"$cmd\""
if [ "${DRY:-0}" != 1 ]; then
    nohup bash "$S/wait_s156.sh" > "$S/wait.log" 2>&1 &
    echo "submitted $JOB; wait_s156.sh is watching in the background (log $S/wait.log)"
fi
