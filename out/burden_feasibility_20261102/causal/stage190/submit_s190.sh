#!/bin/bash
# Stage 190's job (rules in causal/stage190/NOTES.md): one CPU-only Run:ai job, burden-s190b (amendment A1, after
# burden-s190 stopped on its alignment check), with the user's OK ("Check only, decide later", 12 Dec).
# The first version's two code files on the cluster move into stage190/v1/ (nothing is deleted). Read-only checks: test_score190.py passed on stand-ins; the 1 mm and 2 mm
# banks and stage 156's work folder (inputs.npz, facts.json, GEO16.json, parcels.npz) exist on the cluster; stage 156's
# modules there equal the PC's (region_adni.py: the cluster's recorded copy, as in stage 179); stage 179's score179.py
# there is the recorded file. Then it copies score190.py and job_s190.sh into stage190/ (checksums checked), submits,
# and starts wait_s190.sh. DRY=1: checks only.
set -euo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
S=$D/causal/stage190
HOST=aicheadnode
REPO=/nfs/home/nglazman/crl-2/multiview-crl
R=$REPO/$D
A=$R/adni
run() { if [ "${DRY:-0}" = 1 ]; then echo "+ $*"; else "$@"; fi; }
remote() { ssh -o BatchMode=yes "$HOST" "$@"; }
grep -q "TEST SCORE190 PASSES" "$S/test_score190.log" 2> /dev/null || { echo "test_score190.py has not passed"; exit 1; }
for f in bank_n4_192/train_t1.npy bank_n4_192/train_flair.npy bank_n4_192/test_ids.npy bank_n4_96/train_t1.npy \
         bank_n4_192/bank_meta.json bank_n4_96/bank_meta.json stage156/work/inputs.npz stage156/work/facts.json stage156/work/GEO16.json stage156/work/parcels.npz; do
    remote "test -s $A/$f" || { echo "missing on the cluster: adni/$f"; exit 1; }
done
for m in region_adni crop_gate read_map adni_anchors adni_audit shared_measures name_content code_to_code; do
    there=$(remote "sha256sum $R/stage156/$m.py" | cut -c1-64)
    # region_adni.py: the cluster keeps its 8 Dec 11:17 copy (b17ff8214bdd); it differs from the PC's only in
    # adni_score and part D's verdicts, which neither score179.py nor score190.py calls (stage 179's and 190's NOTES)
    [ "$m" = region_adni ] && [ "$there" = b17ff8214bdd037bc311cacd66c270dc9f20e8aeb254188f768ba0b30bac49f6 ] && continue
    [ "$(sha256sum $D/causal/stage156/$m.py | cut -c1-64)" = "$there" ] \
        || { echo "stage156/$m.py differs between the machines"; exit 1; }
done
[ "$(remote "sha256sum $R/stage179/score179.py" | cut -c1-64)" = "$(sha256sum $D/causal/stage179/score179.py | cut -c1-64)" ] \
    || { echo "stage179/score179.py differs between the machines"; exit 1; }
[ "$(remote "sha256sum $R/adni_bank.py" | cut -c1-64)" = "$(sha256sum $D/adni_bank.py | cut -c1-64)" ] \
    || { echo "adni_bank.py differs between the machines"; exit 1; }
jobs=$(remote "runai training standard list --project nglazman --limit 200 2>&1") \
    || { echo "runai cannot list jobs (log in on $HOST with runai login?):"; echo "$jobs" | tail -3; exit 1; }
! grep -q "burden-s190b" <<< "$jobs" || { echo "a burden-s190b job already exists"; exit 1; }
! remote "test -e $A/stage190/score.json" || { echo "adni/stage190/score.json already exists"; exit 1; }
echo "checks passed"
copy() {
    local here there
    here=$(sha256sum "$1" | cut -c1-64)
    there=$(remote "sha256sum $R/$2 2> /dev/null || true" | cut -c1-64)
    if [ "$there" = "$here" ]; then echo "$2 already matches (${here:0:12})"; return; fi
    [ -z "$there" ] || [[ " $moved " == *" $2 "* ]] || { echo "$R/$2 exists and differs"; exit 1; }
    run scp -q -o BatchMode=yes "$1" "$HOST:$R/$2"
    if [ "${DRY:-0}" != 1 ]; then
        [ "$(remote "sha256sum $R/$2" | cut -c1-64)" = "$here" ] || { echo "checksum differs for $2"; exit 1; }
        echo "copied $2 (${here:0:12})"
    fi
}
run remote "mkdir -p $R/stage190"
# the first version (stopped on its alignment check, 12 Dec 13:10-13:27) moves aside, only if it is exactly that version
moved=""
for f in score190.py:d8de6a371ca8 job_s190.sh:5bff24b33ed7; do
    name=${f%%:*} old=${f##*:}
    there=$(remote "sha256sum $R/stage190/$name 2> /dev/null || true" | cut -c1-12)
    if [ "$there" = "$old" ]; then
        run remote "mkdir -p $R/stage190/v1 && mv -n $R/stage190/$name $R/stage190/v1/$name"
        moved="$moved stage190/$name"
    fi
done
copy "$S/score190.py" stage190/score190.py
copy "$S/job_s190.sh" stage190/job_s190.sh
cmd="cd $REPO && bash $D/stage190/job_s190.sh > $D/logs/stage190b.log 2>&1"
run remote "runai training standard submit burden-s190b --project nglazman \
    --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm --cpu-core-request 16 --cpu-core-limit 32 \
    --cpu-memory-request 64G --cpu-memory-limit 128G --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"$cmd\""
[ "${DRY:-0}" = 1 ] && echo "dry run: nothing copied, moved or submitted" || echo "submitted burden-s190b (log $D/logs/stage190b.log)"
if [ "${DRY:-0}" != 1 ]; then
    setsid nohup bash "$S/wait_s190.sh" >> "$S/wait.log" 2>&1 < /dev/null &
    echo "wait_s190.sh started (PID in $S/wait.pid)"
fi
