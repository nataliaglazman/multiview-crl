#!/bin/bash
# Stage 197's job after amendment A3 (rules in causal/stage197/NOTES.md): one CPU-only Run:ai job, burden-s197b, under the
# user's advance OK
# ("If this works run the ADNI run too without my okay", 13 Dec) and, after stage 195 read "they do not", the user's "Ok"
# (amendment A2). Read-only checks first: test_score197.py passed on stand-ins; the 2 mm bank, stage
# 156's work folder and crop masks exist on the cluster; stage 156's modules there equal the PC's (region_adni.py: the
# cluster's recorded copy, as in stages 179 and 190); stage 179's score179.py there is the recorded file. Then it copies
# stretch197.py, score197.py, job_s197b.sh, stage 156's aggregate score.json and the three CPU-only NiftyReg binaries
# (A3) into stage197/ and stage197/binb (checksums checked), submits, and starts wait_s197b.sh. DRY=1: checks only.
set -euo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
S=$D/causal/stage197
HOST=aicheadnode
REPO=/nfs/home/nglazman/crl-2/multiview-crl
R=$REPO/$D
A=$R/adni
run() { if [ "${DRY:-0}" = 1 ]; then echo "+ $*"; else "$@"; fi; }
remote() { ssh -o BatchMode=yes "$HOST" "$@"; }
grep -q "TEST SCORE197 PASSES" "$S/test_score197.log" 2> /dev/null || { echo "test_score197.py has not passed"; exit 1; }
# amendment A2 (13 Dec 08:24): the run no longer waits on stage 195's verdict; the user said "Ok" to running it
! grep -qE '[0-9]{3}_S_[0-9]{3,5}' "$D/causal/stage156/score.json" || { echo "stage 156's score.json holds a subject ID"; exit 1; }
for f in bank_n4_96/train_t1.npy bank_n4_96/val_t1.npy bank_n4_96/test_t1.npy bank_n4_96/train_ids.npy \
         bank_n4_96/manifest.csv stage156/work/inputs.npz stage156/work/facts.json stage105/anchors.csv \
         stage138/freesurfer.csv stage144/ae96/trained.npz stage144/ae96/untrained.npz; do
    remote "test -s $A/$f" || { echo "missing on the cluster: adni/$f"; exit 1; }
done
for f in stage156/crops_anat.npz stage156/crops.json; do
    remote "test -s $R/$f" || { echo "missing on the cluster: $f"; exit 1; }
done
for m in region_adni crop_gate read_map adni_anchors adni_audit shared_measures name_content code_to_code; do
    there=$(remote "sha256sum $R/stage156/$m.py" | cut -c1-64)
    # region_adni.py: the cluster keeps its 8 Dec 11:17 copy (b17ff8214bdd); it differs from the PC's only in
    # adni_score and part D's verdicts, which score197.py does not call (stages 179 and 190's NOTES)
    [ "$m" = region_adni ] && [ "$there" = b17ff8214bdd037bc311cacd66c270dc9f20e8aeb254188f768ba0b30bac49f6 ] && continue
    [ "$(sha256sum $D/causal/stage156/$m.py | cut -c1-64)" = "$there" ] \
        || { echo "stage156/$m.py differs between the machines"; exit 1; }
done
[ "$(remote "sha256sum $R/stage179/score179.py" | cut -c1-64)" = "$(sha256sum $D/causal/stage179/score179.py | cut -c1-64)" ] \
    || { echo "stage179/score179.py differs between the machines"; exit 1; }
[ "$(remote "sha256sum $R/stage156/crops_anat.npz" | cut -c1-64)" = "$(sha256sum $D/causal/stage156/crops_anat.npz | cut -c1-64)" ] \
    || { echo "stage156/crops_anat.npz differs between the machines"; exit 1; }
jobs=$(remote "runai training standard list --project nglazman --limit 200 2>&1") \
    || { echo "runai cannot list jobs (log in on $HOST with runai login?):"; echo "$jobs" | tail -3; exit 1; }
! grep -q "burden-s197b" <<< "$jobs" || { echo "a burden-s197b job already exists"; exit 1; }
! remote "test -e $A/stage197b/score.json" || { echo "adni/stage197b/score.json already exists"; exit 1; }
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
run remote "mkdir -p $R/stage197/binb"
copy "$S/stretch197.py" stage197/stretch197.py
copy "$S/score197.py" stage197/score197.py
copy "$S/job_s197b.sh" stage197/job_s197b.sh
copy "$D/causal/stage156/score.json" stage197/stage156_score.json
NR=/tmp/claude-9972/-home-ng24-projects-multiview-crl/774476b4-837d-4af9-bdf8-017b5dd3b602/scratchpad/niftyreg-cpu/reg-apps  # amendment A3: CPU-only builds of NiftyReg 1.5.78
for t in reg_aladin reg_f3d reg_jacobian; do copy "$NR/$t" stage197/binb/$t; done
run remote "chmod +x $R/stage197/binb/reg_aladin $R/stage197/binb/reg_f3d $R/stage197/binb/reg_jacobian"
cmd="cd $REPO && bash $D/stage197/job_s197b.sh > $D/logs/stage197b.log 2>&1"
run remote "runai training standard submit burden-s197b --project nglazman \
    --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm --cpu-core-request 32 --cpu-core-limit 32 \
    --cpu-memory-request 64G --cpu-memory-limit 128G --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"$cmd\""
[ "${DRY:-0}" = 1 ] && echo "dry run: nothing copied or submitted" || echo "submitted burden-s197b (log $D/logs/stage197b.log)"
if [ "${DRY:-0}" != 1 ]; then
    setsid nohup bash "$S/wait_s197b.sh" >> "$S/wait.log" 2>&1 < /dev/null &
    echo "wait_s197b.sh started (PID in $S/wait.pid)"
fi
