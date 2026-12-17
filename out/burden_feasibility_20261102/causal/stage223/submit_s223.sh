#!/bin/bash
# Stage 223's job (rules in causal/stage223/NOTES.md): one CPU-only Run:ai job, burden-s223, running job_s223.sh, then
# wait_s223.sh, which copies back score.json, rules.txt and the log. Submitted only with the user's OK. Read-only checks
# first: the stand-in test passed; stages 218 and 216 have been read, and the cluster's score.json of each is the PC's
# (stage 218's verdicts choose the codes R223b reads); every input exists on the cluster; the modules the job imports
# are the PC's. Then it copies score223.py, job_s223.sh and the stage 212 and 156 score.json copies into stage223/
# (checksums checked), submits, and starts wait_s223.sh. No ADNI data moves. DRY=1: checks only.
set -euo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
S=$D/causal/stage223
HOST=aicheadnode
REPO=/nfs/home/nglazman/crl-2/multiview-crl
R=$REPO/$D
A=$R/adni
run() { if [ "${DRY:-0}" = 1 ]; then echo "+ $*"; else "$@"; fi; }
remote() { ssh -o BatchMode=yes "$HOST" "$@"; }
same() { [ "$(remote "sha256sum $1" | cut -c1-64)" = "$(sha256sum "$2" | cut -c1-64)" ]; }
grep -q "TEST SCORE223 PASSES" "$S/test_score223.log" 2> /dev/null || { echo "test_score223.py has not passed"; exit 1; }
cmp -s "$S/stage212_score.json" "$D/causal/stage212/run/score.json" || { echo "stage212_score.json is not stage 212's"; exit 1; }
cmp -s "$S/stage156_score.json" "$D/causal/stage156/score.json" || { echo "stage156_score.json is not stage 156's"; exit 1; }
for f in "$S/stage212_score.json" "$S/stage156_score.json"; do
    ! grep -qE '[0-9]{3}_S_[0-9]{3,5}' "$f" || { echo "$f holds a subject ID"; exit 1; }
done
for st in 218 216; do
    [ -s "$D/causal/stage$st/run/score.json" ] || { echo "stage $st has not been read on the PC"; exit 1; }
    ! grep -q '"stopped"' "$D/causal/stage$st/run/score.json" || { echo "stage $st stopped on a check"; exit 1; }
done
need="bank_n4_96/manifest.csv stage156/work/inputs.npz stage105/anchors.csv stage138/freesurfer.csv"
need="$need stage144/ae96/trained.npz stage144/ae96/untrained.npz stage212/score.json stage212/parcels212.npz"
need="$need stage218/score.json stage216/score.json"
for split in train val test; do
    for k in t1 flair ids; do need="$need bank_n4_96/${split}_$k.npy"; done
done
for s in 42 1 2; do need="$need stage131/exports/adni_n4_96_codebatch_predict1_c20_20k_j3_s$s.npz"; done
for s in 42 1 2; do need="$need stage218/exports/s${s}_160k.npz stage216/exports/s${s}_80k.npz"; done
missing=$(remote "cd $A && for f in $need; do test -s \$f || echo \$f; done")
[ -z "$missing" ] || { echo "missing on the cluster: $missing"; exit 1; }
same "$A/stage212/score.json" "$D/causal/stage212/run/score.json" || { echo "the cluster's stage 212 score.json differs"; exit 1; }
same "$A/stage212/parcels212.npz" "$D/causal/stage212/run/parcels212.npz" || { echo "the cluster's parcel maps differ"; exit 1; }
same "$A/stage218/score.json" "$D/causal/stage218/run/score.json" || { echo "the cluster's stage 218 score.json differs"; exit 1; }
same "$A/stage216/score.json" "$D/causal/stage216/run/score.json" || { echo "the cluster's stage 216 score.json differs"; exit 1; }
same "$R/stage156/crops_anat.npz" "$D/causal/stage156/crops_anat.npz" || { echo "stage156/crops_anat.npz differs"; exit 1; }
for m in region_adni crop_gate read_map adni_anchors adni_audit shared_measures name_content code_to_code; do
    there=$(remote "sha256sum $R/stage156/$m.py" | cut -c1-64)
    # region_adni.py: the cluster keeps its 8 Dec 11:17 copy (b17ff8214bdd); it differs from the PC's only in
    # adni_score and part D's verdicts, which score223.py does not call (stages 179, 190, 198, 199 and 218's notes)
    [ "$m" = region_adni ] && [ "$there" = b17ff8214bdd037bc311cacd66c270dc9f20e8aeb254188f768ba0b30bac49f6 ] && continue
    [ "$(sha256sum $D/causal/stage156/$m.py | cut -c1-64)" = "$there" ] \
        || { echo "stage156/$m.py differs between the machines"; exit 1; }
done
same "$R/stage179/score179.py" "$D/causal/stage179/score179.py" || { echo "stage179/score179.py differs"; exit 1; }
same "$R/stage212/score212.py" "$D/causal/stage212/score212.py" || { echo "stage212/score212.py differs"; exit 1; }
same "$R/stage213/score213.py" "$D/causal/stage213/score213.py" || { echo "stage213/score213.py differs"; exit 1; }
same "$R/stage218/score218.py" "$D/causal/stage218/score218.py" || { echo "stage218/score218.py differs"; exit 1; }
jobs=$(remote "runai training standard list --project nglazman --page-size 200 2>&1") \
    || { echo "runai cannot list jobs (log in on $HOST with runai login?):"; echo "$jobs" | tail -3; exit 1; }
! grep -q "burden-s223" <<< "$jobs" || { echo "a burden-s223 job already exists"; exit 1; }
! remote "test -e $A/stage223" || { echo "adni/stage223 already exists"; exit 1; }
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
run remote "mkdir -p $R/stage223"
for f in score223.py job_s223.sh stage212_score.json stage156_score.json; do copy "$S/$f" "stage223/$f"; done
cmd="cd $REPO && bash $D/stage223/job_s223.sh >> $D/logs/stage223.log 2>&1"
run remote "runai training standard submit burden-s223 --project nglazman \
    --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm \
    --cpu-core-request 32 --cpu-core-limit 32 --cpu-memory-request 64G --cpu-memory-limit 128G \
    --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"$cmd\""
if [ "${DRY:-0}" = 1 ]; then
    echo "dry run: nothing copied or submitted"
else
    echo "submitted burden-s223"
    mkdir -p "$S/run"; setsid nohup bash "$S/wait_s223.sh" >> "$S/run/wait.log" 2>&1 < /dev/null &
    echo "wait_s223.sh started (PID in $S/run/wait.pid)"
fi
