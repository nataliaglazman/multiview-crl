#!/bin/bash
# Stage 200's job (rules in causal/stage200/NOTES.md): one CPU-only Run:ai job, burden-s200, submitted only with the
# user's OK. Read-only checks first: test_score200.py passed on stand-ins; stage 156's and stage 197's aggregate
# score.json files hold no subject ID; the 2 mm bank, stage 156's work folder (inputs and parcels), stage 197b's maps and
# stage 156's subject inputs exist on the cluster; the cluster's stage 197b score.json is the PC's (so its maps are the
# ones stage 197 read); stage 156's crops and modules there equal the PC's (region_adni.py: the cluster's recorded copy,
# as stages 179, 190, 198 and 199); stage 179's score179.py and stage 197's score197.py there are the PC's. Then it
# copies score200.py, job_s200.sh and the two score.json files into stage200/ (checksums checked), submits, and starts
# wait_s200.sh. The job log is appended to, never overwritten. DRY=1: checks only.
set -euo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
S=$D/causal/stage200
HOST=aicheadnode
REPO=/nfs/home/nglazman/crl-2/multiview-crl
R=$REPO/$D
A=$R/adni
run() { if [ "${DRY:-0}" = 1 ]; then echo "+ $*"; else "$@"; fi; }
remote() { ssh -o BatchMode=yes "$HOST" "$@"; }
same() { [ "$(remote "sha256sum $1" | cut -c1-64)" = "$(sha256sum "$2" | cut -c1-64)" ]; }
grep -q "TEST SCORE200 PASSES" "$S/test_score200.log" 2> /dev/null || { echo "test_score200.py has not passed"; exit 1; }
cmp -s "$S/stage156_score.json" "$D/causal/stage156/score.json" || { echo "stage156_score.json is not stage 156's"; exit 1; }
cmp -s "$S/stage197_score.json" "$D/causal/stage197/score.json" || { echo "stage197_score.json is not stage 197's"; exit 1; }
for f in "$S/stage156_score.json" "$S/stage197_score.json"; do
    ! grep -qE '[0-9]{3}_S_[0-9]{3,5}' "$f" || { echo "$f holds a subject ID"; exit 1; }
done
need="bank_n4_96/manifest.csv stage156/work/inputs.npz stage156/work/parcels.npz stage105/anchors.csv"
need="$need stage138/freesurfer.csv stage144/ae96/trained.npz stage144/ae96/untrained.npz stage197b/maps/stretch197.json"
for split in train val test; do
    for k in t1 flair ids; do need="$need bank_n4_96/${split}_$k.npy"; done
    for k in jac ids; do need="$need stage197b/maps/${split}_$k.npy"; done
done
for s in 42 1 2; do need="$need stage131/exports/adni_n4_96_codebatch_predict1_c20_20k_j3_s$s.npz"; done
missing=$(remote "cd $A && for f in $need; do test -s \$f || echo \$f; done")
[ -z "$missing" ] || { echo "missing on the cluster: $missing"; exit 1; }
same "$A/stage197b/score.json" "$D/causal/stage197/score.json" || { echo "the cluster's stage 197b score.json differs"; exit 1; }
same "$R/stage156/crops_anat.npz" "$D/causal/stage156/crops_anat.npz" || { echo "stage156/crops_anat.npz differs"; exit 1; }
for m in region_adni crop_gate read_map adni_anchors adni_audit shared_measures name_content code_to_code; do
    there=$(remote "sha256sum $R/stage156/$m.py" | cut -c1-64)
    # region_adni.py: the cluster keeps its 8 Dec 11:17 copy (b17ff8214bdd); it differs from the PC's only in
    # adni_score and part D's verdicts, which score200.py does not call (stages 179, 190, 198 and 199's NOTES)
    [ "$m" = region_adni ] && [ "$there" = b17ff8214bdd037bc311cacd66c270dc9f20e8aeb254188f768ba0b30bac49f6 ] && continue
    [ "$(sha256sum $D/causal/stage156/$m.py | cut -c1-64)" = "$there" ] \
        || { echo "stage156/$m.py differs between the machines"; exit 1; }
done
same "$R/stage179/score179.py" "$D/causal/stage179/score179.py" || { echo "stage179/score179.py differs"; exit 1; }
same "$R/stage197/score197.py" "$D/causal/stage197/score197.py" || { echo "stage197/score197.py differs"; exit 1; }
jobs=$(remote "runai training standard list --project nglazman --limit 200 2>&1") \
    || { echo "runai cannot list jobs (log in on $HOST with runai login?):"; echo "$jobs" | tail -3; exit 1; }
! grep -q "burden-s200" <<< "$jobs" || { echo "a burden-s200 job already exists"; exit 1; }
! remote "test -e $A/stage200/score.json" || { echo "adni/stage200/score.json already exists"; exit 1; }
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
run remote "mkdir -p $R/stage200"
copy "$S/score200.py" stage200/score200.py
copy "$S/job_s200.sh" stage200/job_s200.sh
copy "$S/stage156_score.json" stage200/stage156_score.json
copy "$S/stage197_score.json" stage200/stage197_score.json
cmd="cd $REPO && bash $D/stage200/job_s200.sh >> $D/logs/stage200.log 2>&1"
run remote "runai training standard submit burden-s200 --project nglazman \
    --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm --cpu-core-request 32 --cpu-core-limit 32 \
    --cpu-memory-request 64G --cpu-memory-limit 128G --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"$cmd\""
[ "${DRY:-0}" = 1 ] && echo "dry run: nothing copied or submitted" || echo "submitted burden-s200 (log $D/logs/stage200.log)"
if [ "${DRY:-0}" != 1 ]; then
    setsid nohup bash "$S/wait_s200.sh" >> "$S/wait.log" 2>&1 < /dev/null &
    echo "wait_s200.sh started (PID in $S/wait.pid)"
fi
