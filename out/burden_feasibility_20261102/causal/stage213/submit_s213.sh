#!/bin/bash
# Stage 213's jobs (rules in causal/stage213/NOTES.md): three Run:ai GPU jobs (any GPU), burden-s213-s42, -s1 and -s2,
# then wait_s213.sh, which submits the CPU scoring job burden-s213-score once all three are DONE. Submitted only with
# the user's OK. Read-only checks first: both test logs pass; the copy of stage 212's aggregate score.json is the PC's
# and holds no subject ID; the cluster's stage 212 score.json and parcel maps are the PC's (so the boxes and the bar are
# the ones stage 212 read); the 2 mm bank (T1, FLAIR, ids), stage 156's work folder and the inputs that rebuild its
# subjects exist on the cluster; stage 156's crops and modules there equal the PC's (region_adni.py: the cluster's
# recorded copy, as stages 179 to 212); stage 179's score179.py and stage 212's score212.py there are the PC's; no
# burden-s213 job, run or result exists. Then it copies box_infonce.py, score213.py, the two job scripts and the
# score.json copy into stage213/ (checksums checked), submits, and starts wait_s213.sh. No ADNI data moves. The job logs
# are appended to, never overwritten. DRY=1: checks only.
set -euo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
S=$D/causal/stage213
HOST=aicheadnode
REPO=/nfs/home/nglazman/crl-2/multiview-crl
R=$REPO/$D
A=$R/adni
SEEDS="42 1 2"
run() { if [ "${DRY:-0}" = 1 ]; then echo "+ $*"; else "$@"; fi; }
remote() { ssh -o BatchMode=yes "$HOST" "$@"; }
same() { [ "$(remote "sha256sum $1" | cut -c1-64)" = "$(sha256sum "$2" | cut -c1-64)" ]; }
grep -q "TEST BOX_INFONCE PASSES" "$S/test_box_infonce.log" 2> /dev/null || { echo "test_box_infonce.py has not passed"; exit 1; }
grep -q "TEST SCORE213 PASSES" "$S/test_score213.log" 2> /dev/null || { echo "test_score213.py has not passed"; exit 1; }
cmp -s "$S/stage212_score.json" "$D/causal/stage212/run/score.json" || { echo "stage212_score.json is not stage 212's"; exit 1; }
! grep -qE '[0-9]{3}_S_[0-9]{3,5}' "$S/stage212_score.json" || { echo "stage212_score.json holds a subject ID"; exit 1; }
need="bank_n4_96/manifest.csv stage156/work/inputs.npz stage105/anchors.csv stage138/freesurfer.csv"
need="$need stage144/ae96/trained.npz stage144/ae96/untrained.npz stage212/score.json stage212/parcels212.npz"
for split in train val test; do
    for k in t1 flair ids; do need="$need bank_n4_96/${split}_$k.npy"; done
done
for s in 42 1 2; do need="$need stage131/exports/adni_n4_96_codebatch_predict1_c20_20k_j3_s$s.npz"; done
missing=$(remote "cd $A && for f in $need; do test -s \$f || echo \$f; done")
[ -z "$missing" ] || { echo "missing on the cluster: $missing"; exit 1; }
same "$A/stage212/score.json" "$D/causal/stage212/run/score.json" || { echo "the cluster's stage 212 score.json differs"; exit 1; }
same "$A/stage212/parcels212.npz" "$D/causal/stage212/run/parcels212.npz" || { echo "the cluster's parcel maps differ"; exit 1; }
same "$R/stage156/crops_anat.npz" "$D/causal/stage156/crops_anat.npz" || { echo "stage156/crops_anat.npz differs"; exit 1; }
for m in region_adni crop_gate read_map adni_anchors adni_audit shared_measures name_content code_to_code; do
    there=$(remote "sha256sum $R/stage156/$m.py" | cut -c1-64)
    # region_adni.py: the cluster keeps its 8 Dec 11:17 copy (b17ff8214bdd); it differs from the PC's only in
    # adni_score and part D's verdicts, which score213.py does not call (stages 179, 190, 198 and 199's NOTES)
    [ "$m" = region_adni ] && [ "$there" = b17ff8214bdd037bc311cacd66c270dc9f20e8aeb254188f768ba0b30bac49f6 ] && continue
    [ "$(sha256sum $D/causal/stage156/$m.py | cut -c1-64)" = "$there" ] \
        || { echo "stage156/$m.py differs between the machines"; exit 1; }
done
same "$R/stage179/score179.py" "$D/causal/stage179/score179.py" || { echo "stage179/score179.py differs"; exit 1; }
same "$R/stage212/score212.py" "$D/causal/stage212/score212.py" || { echo "stage212/score212.py differs"; exit 1; }
jobs=$(remote "runai training standard list --project nglazman --page-size 200 2>&1") \
    || { echo "runai cannot list jobs (log in on $HOST with runai login?):"; echo "$jobs" | tail -3; exit 1; }
! grep -q "burden-s213" <<< "$jobs" || { echo "a burden-s213 job already exists"; exit 1; }
! remote "test -e $A/stage213" || { echo "adni/stage213 already exists"; exit 1; }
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
run remote "mkdir -p $R/stage213"
for f in box_infonce.py score213.py job_train213.sh job_score213.sh stage212_score.json; do copy "$S/$f" "stage213/$f"; done
for seed in $SEEDS; do
    cmd="cd $REPO && bash $D/stage213/job_train213.sh $seed >> $D/logs/stage213_s$seed.log 2>&1"
    run remote "runai training standard submit burden-s213-s$seed --project nglazman \
        --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm \
        --gpu-devices-request 1 --cpu-core-request 8 --cpu-core-limit 16 \
        --cpu-memory-request 32G --cpu-memory-limit 64G \
        --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"$cmd\""
done
[ "${DRY:-0}" = 1 ] && echo "dry run: nothing copied or submitted" || echo "submitted burden-s213-s42, -s1, -s2"
if [ "${DRY:-0}" != 1 ]; then
    mkdir -p "$S/run"; setsid nohup bash "$S/wait_s213.sh" >> "$S/run/wait.log" 2>&1 < /dev/null &
    echo "wait_s213.sh started (PID in $S/run/wait.pid)"
fi
