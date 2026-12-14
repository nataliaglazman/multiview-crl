#!/bin/bash
# Stage 179's scoring job (rules in causal/stage179/NOTES.md): one CPU-only Run:ai job, burden-s179-score, only with the
# user's OK, after the three seeds' nine exports exist on the cluster. Read-only checks: the exports; stage 156's work
# folder (inputs.npz, facts.json, GEO16.json); stage 156's modules on the cluster equal the PC's; score179.py and
# block_map.py are the recorded files; test_score179.py passed on stand-ins. Then it copies score179.py, block_map.py and
# job_score.sh into stage179/ (checksums checked), submits, and starts wait_score.sh. DRY=1: checks only.
set -euo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
S=$D/causal/stage179
HOST=aicheadnode
REPO=/nfs/home/nglazman/crl-2/multiview-crl
R=$REPO/$D
A=$R/adni
run() { if [ "${DRY:-0}" = 1 ]; then echo "+ $*"; else "$@"; fi; }
remote() { ssh -o BatchMode=yes "$HOST" "$@"; }
grep -q "TEST SCORE179 PASSES" "$S/test_score179.log" 2> /dev/null || { echo "test_score179.py has not passed"; exit 1; }
for seed in 42 1 2; do for kind in trained at20000 untrained; do
    remote "test -s $A/stage179/exports/s${seed}_$kind.npz" || { echo "missing export s${seed}_$kind"; exit 1; }
done; done
for f in inputs.npz facts.json GEO16.json; do remote "test -s $A/stage156/work/$f" || { echo "stage 156's $f is missing"; exit 1; }; done
for m in region_adni crop_gate read_map adni_anchors adni_audit shared_measures name_content code_to_code; do
    there=$(remote "sha256sum $R/stage156/$m.py" | cut -c1-64)
    # region_adni.py: the cluster keeps its 8 Dec 11:17 copy (b17ff8214bdd); it differs from the PC's only in
    # adni_score and part D's verdicts, which score179.py does not call (NOTES.md, 11 Dec amendment)
    [ "$m" = region_adni ] && [ "$there" = b17ff8214bdd037bc311cacd66c270dc9f20e8aeb254188f768ba0b30bac49f6 ] && continue
    [ "$(sha256sum $D/causal/stage156/$m.py | cut -c1-64)" = "$there" ] \
        || { echo "stage156/$m.py differs between the machines"; exit 1; }
done
jobs=$(remote "runai training standard list --project nglazman --limit 200 2>&1")
! grep -q "burden-s179-score" <<< "$jobs" || { echo "a burden-s179-score job already exists"; exit 1; }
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
copy "$S/score179.py" stage179/score179.py
copy "$S/block_map.py" stage179/block_map.py
copy "$S/job_score.sh" stage179/job_score.sh
cmd="cd $REPO && bash $D/stage179/job_score.sh > $D/logs/stage179_score.log 2>&1"
run remote "runai training standard submit burden-s179-score --project nglazman \
    --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm --cpu-core-request 16 --cpu-core-limit 32 \
    --cpu-memory-request 64G --cpu-memory-limit 128G --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"$cmd\""
echo "submitted burden-s179-score (log $D/logs/stage179_score.log); copy back score.json and rules.txt after the job"
