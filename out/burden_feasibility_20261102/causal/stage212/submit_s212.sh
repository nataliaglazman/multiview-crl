#!/bin/bash
# Stage 212's job (rules in causal/stage212/NOTES.md): one CPU-only Run:ai job, burden-s212, submitted only with the
# user's OK. Read-only checks first: test_score212.py passed on stand-ins; stage 156's and stage 200's aggregate
# score.json files are the PC's copies and hold no subject ID; the cluster's stage 200 score.json is the PC's (so the
# GEO64 check compares with what that job wrote); the 2 mm bank, stage 156's work folder (inputs and parcels) and the
# inputs that rebuild its subjects exist on the cluster; stage 156's crops and modules there equal the PC's
# (region_adni.py: the cluster's recorded copy, as stages 179, 190, 198, 199, 200 and 211); stage 179's score179.py
# there is the PC's; no burden-s212 job and no result exist. Then it copies score212.py, job_s212.sh and the two
# score.json files into stage212/ (checksums checked), submits, and starts wait_s212.sh. No ADNI data moves. The job log
# is appended to, never overwritten. DRY=1: checks only.
set -euo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
S=$D/causal/stage212
HOST=aicheadnode
REPO=/nfs/home/nglazman/crl-2/multiview-crl
R=$REPO/$D
A=$R/adni
run() { if [ "${DRY:-0}" = 1 ]; then echo "+ $*"; else "$@"; fi; }
remote() { ssh -o BatchMode=yes "$HOST" "$@"; }
same() { [ "$(remote "sha256sum $1" | cut -c1-64)" = "$(sha256sum "$2" | cut -c1-64)" ]; }
grep -q "TEST SCORE212 PASSES" "$S/test_score212.log" 2> /dev/null || { echo "test_score212.py has not passed"; exit 1; }
cmp -s "$S/stage156_score.json" "$D/causal/stage156/score.json" || { echo "stage156_score.json is not stage 156's"; exit 1; }
cmp -s "$S/stage200_score.json" "$D/causal/stage200/score.json" || { echo "stage200_score.json is not stage 200's"; exit 1; }
for f in "$S/stage156_score.json" "$S/stage200_score.json"; do
    ! grep -qE '[0-9]{3}_S_[0-9]{3,5}' "$f" || { echo "$f holds a subject ID"; exit 1; }
done
need="bank_n4_96/manifest.csv stage156/work/inputs.npz stage156/work/parcels.npz stage105/anchors.csv"
need="$need stage138/freesurfer.csv stage144/ae96/trained.npz stage144/ae96/untrained.npz"
for split in train val test; do
    for k in t1 ids; do need="$need bank_n4_96/${split}_$k.npy"; done
done
for s in 42 1 2; do need="$need stage131/exports/adni_n4_96_codebatch_predict1_c20_20k_j3_s$s.npz"; done
missing=$(remote "cd $A && for f in $need; do test -s \$f || echo \$f; done")
[ -z "$missing" ] || { echo "missing on the cluster: $missing"; exit 1; }
same "$A/stage200/score.json" "$D/causal/stage200/score.json" || { echo "the cluster's stage 200 score.json differs"; exit 1; }
same "$R/stage156/crops_anat.npz" "$D/causal/stage156/crops_anat.npz" || { echo "stage156/crops_anat.npz differs"; exit 1; }
for m in region_adni crop_gate read_map adni_anchors adni_audit shared_measures name_content code_to_code; do
    there=$(remote "sha256sum $R/stage156/$m.py" | cut -c1-64)
    # region_adni.py: the cluster keeps its 8 Dec 11:17 copy (b17ff8214bdd); it differs from the PC's only in
    # adni_score and part D's verdicts, which score212.py does not call (stages 179, 190, 198 and 199's NOTES)
    [ "$m" = region_adni ] && [ "$there" = b17ff8214bdd037bc311cacd66c270dc9f20e8aeb254188f768ba0b30bac49f6 ] && continue
    [ "$(sha256sum $D/causal/stage156/$m.py | cut -c1-64)" = "$there" ] \
        || { echo "stage156/$m.py differs between the machines"; exit 1; }
done
same "$R/stage179/score179.py" "$D/causal/stage179/score179.py" || { echo "stage179/score179.py differs"; exit 1; }
jobs=$(remote "runai training standard list --project nglazman --page-size 200 2>&1") \
    || { echo "runai cannot list jobs (log in on $HOST with runai login?):"; echo "$jobs" | tail -3; exit 1; }
! grep -qw "burden-s212" <<< "$jobs" || { echo "a burden-s212 job already exists"; exit 1; }
! remote "test -e $A/stage212/score.json" || { echo "adni/stage212/score.json already exists"; exit 1; }
echo "checks passed"
copy() {
    local here there
    here=$(sha256sum "$1" | cut -c1-64)
    there=$(remote "sha256sum $R/$2 2> /dev/null || true" | cut -c1-64)
    if [ "$there" = "$here" ]; then echo "$2 already matches (${here:0:12})"; return; fi
    [ -z "$there" ] || { echo "$R/$2 exists and differs"; exit 1; }
    run scp -q -o BatchMode=yes "$1" "$HOST:$R/$2"
    if [ "${DRY:-0}" != 1 ]; then
        [ "$(remote "sha256sum $R/$2" | cut -c1-64)" = "$here" ] || { echo "checksum differs for $2"; exit 1; }
        echo "copied $2 (${here:0:12})"
    fi
}
run remote "mkdir -p $R/stage212"
copy "$S/score212.py" stage212/score212.py
copy "$S/job_s212.sh" stage212/job_s212.sh
copy "$S/stage156_score.json" stage212/stage156_score.json
copy "$S/stage200_score.json" stage212/stage200_score.json
cmd="cd $REPO && bash $D/stage212/job_s212.sh >> $D/logs/stage212.log 2>&1"
run remote "runai training standard submit burden-s212 --project nglazman \
    --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm --cpu-core-request 32 --cpu-core-limit 32 \
    --cpu-memory-request 64G --cpu-memory-limit 128G --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"$cmd\""
[ "${DRY:-0}" = 1 ] && echo "dry run: nothing copied or submitted" || echo "submitted burden-s212 (log $D/logs/stage212.log)"
if [ "${DRY:-0}" != 1 ]; then
    mkdir -p "$S/run"; setsid nohup bash "$S/wait_s212.sh" >> "$S/run/wait.log" 2>&1 < /dev/null &
    echo "wait_s212.sh started (PID in $S/run/wait.pid)"
fi
