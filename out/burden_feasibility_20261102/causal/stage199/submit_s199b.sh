#!/bin/bash
# Stage 199's run 2 (amendment A1 in causal/stage199/NOTES.md: TailCode gauge "running"): one GPU Run:ai job (any type; A100s were full), burden-s199b, submitted only with the user's
# OK. Read-only checks first: test_supervise199.py passed on stand-ins; stage 156's aggregate score.json holds no
# subject ID; the 2 mm bank (T1, its residual, FLAIR, every split), stage 156's work folder and stage 156's subject
# inputs exist on the cluster; the cluster's warm.py is stage 131's (69506dc92387) and its reference flags are the PC's;
# stage 156's modules there equal the PC's (region_adni.py: the cluster's recorded copy, as stages 179, 190 and 198);
# stage 179's score179.py there is the PC's. Then it copies supervise199.py (with --gauge), job_s199b.sh and stage 156's score.json into
# stage199b/ (checksums checked), submits, and starts wait_s199b.sh; the first run's stage199/ is left as it is. The job log is appended to, never overwritten.
# DRY=1: checks only.
set -euo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
S=$D/causal/stage199
HOST=aicheadnode
REPO=/nfs/home/nglazman/crl-2/multiview-crl
R=$REPO/$D
A=$R/adni
run() { if [ "${DRY:-0}" = 1 ]; then echo "+ $*"; else "$@"; fi; }
remote() { ssh -o BatchMode=yes "$HOST" "$@"; }
grep -q "TEST SUPERVISE199 PASSES" "$S/test_supervise199_a1.log" 2> /dev/null || { echo "test_supervise199.py has not passed"; exit 1; }
cmp -s "$S/stage156_score.json" "$D/causal/stage156/score.json" || { echo "stage156_score.json is not stage 156's"; exit 1; }
! grep -qE '[0-9]{3}_S_[0-9]{3,5}' "$S/stage156_score.json" || { echo "stage 156's score.json holds a subject ID"; exit 1; }
need="bank_n4_96/manifest.csv stage156/work/inputs.npz stage105/anchors.csv stage138/freesurfer.csv"
need="$need stage144/ae96/trained.npz stage144/ae96/untrained.npz"
for split in train val test; do
    for k in t1 t1_res flair ids; do need="$need bank_n4_96/${split}_$k.npy"; done
done
for s in 42 1 2; do need="$need stage131/exports/adni_n4_96_codebatch_predict1_c20_20k_j3_s$s.npz"; done
missing=$(remote "cd $A && for f in $need; do test -s \$f || echo \$f; done")
[ -z "$missing" ] || { echo "missing on the cluster: $missing"; exit 1; }
[ "$(remote "sha256sum $R/warm.py" | cut -c1-12)" = 69506dc92387 ] || { echo "the cluster's warm.py changed"; exit 1; }
[ "$(remote "sha256sum $R/reference/flags.txt" | cut -c1-64)" = "$(sha256sum $D/reference/flags.txt | cut -c1-64)" ] \
    || { echo "reference/flags.txt differs between the machines"; exit 1; }
for m in region_adni crop_gate read_map adni_anchors adni_audit shared_measures name_content code_to_code; do
    there=$(remote "sha256sum $R/stage156/$m.py" | cut -c1-64)
    # region_adni.py: the cluster keeps its 8 Dec 11:17 copy (b17ff8214bdd); it differs from the PC's only in
    # adni_score and part D's verdicts, which supervise199.py does not call (stages 179, 190 and 198's NOTES)
    [ "$m" = region_adni ] && [ "$there" = b17ff8214bdd037bc311cacd66c270dc9f20e8aeb254188f768ba0b30bac49f6 ] && continue
    [ "$(sha256sum $D/causal/stage156/$m.py | cut -c1-64)" = "$there" ] \
        || { echo "stage156/$m.py differs between the machines"; exit 1; }
done
[ "$(remote "sha256sum $R/stage179/score179.py" | cut -c1-64)" = "$(sha256sum $D/causal/stage179/score179.py | cut -c1-64)" ] \
    || { echo "stage179/score179.py differs between the machines"; exit 1; }
remote "test ! -e $R/stage90/warm.py && test ! -e $R/stage156/warm.py && test ! -e $R/stage179/warm.py" \
    || { echo "a warm.py would shadow the cluster's"; exit 1; }
jobs=$(remote "runai training standard list --project nglazman --limit 200 2>&1") \
    || { echo "runai cannot list jobs (log in on $HOST with runai login?):"; echo "$jobs" | tail -3; exit 1; }
! grep -qw "burden-s199b" <<< "$jobs" || { echo "a burden-s199b job already exists"; exit 1; }
! remote "test -e $A/stage199b/score.json" || { echo "adni/stage199b/score.json already exists"; exit 1; }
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
run remote "mkdir -p $R/stage199b"
copy "$S/supervise199.py" stage199b/supervise199.py
copy "$S/job_s199b.sh" stage199b/job_s199b.sh
copy "$S/stage156_score.json" stage199b/stage156_score.json
cmd="cd $REPO && bash $D/stage199b/job_s199b.sh >> $D/logs/stage199b.log 2>&1"
run remote "runai training standard submit burden-s199b --project nglazman \
    --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm \
    --gpu-devices-request 1 --cpu-core-request 16 --cpu-core-limit 32 \
    --cpu-memory-request 64G --cpu-memory-limit 128G \
    --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"$cmd\""
[ "${DRY:-0}" = 1 ] && echo "dry run: nothing copied or submitted" || echo "submitted burden-s199b (log $D/logs/stage199b.log)"
if [ "${DRY:-0}" != 1 ]; then
    mkdir -p "$S/run2"; setsid nohup bash "$S/wait_s199b.sh" >> "$S/run2/wait.log" 2>&1 < /dev/null &
    echo "wait_s199b.sh started (PID in $S/run2/wait.pid)"
fi
