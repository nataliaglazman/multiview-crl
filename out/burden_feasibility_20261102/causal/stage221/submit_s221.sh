#!/bin/bash
# Stage 221's job (rules in causal/stage221/NOTES.md): one CPU-only Run:ai job, burden-s221, submitted only with the
# user's OK and after stage 218's result. Read-only checks first: test_score221.py passed; stage 218's score.json and
# the 160,000- and 80,000-step exports exist on the cluster; the 2 mm bank's ids, stage 156's work folder and the inputs
# that rebuild its subjects exist; stage 156's modules and stage 179's scorer there are the PC's; no burden-s221 job
# and no result exist. Then it copies score221.py, job_s221.sh and the PC's width code (adni_width, chart_check and the
# local modules they import) into stage221/ (checksums checked), submits, and starts wait_s221.sh. No ADNI data moves. DRY=1: checks only.
set -euo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
S=$D/causal/stage221
HOST=aicheadnode
REPO=/nfs/home/nglazman/crl-2/multiview-crl
R=$REPO/$D
A=$R/adni
run() { if [ "${DRY:-0}" = 1 ]; then echo "+ $*"; else "$@"; fi; }
remote() { ssh -o BatchMode=yes "$HOST" "$@"; }
same() { [ "$(remote "sha256sum $1" | cut -c1-64)" = "$(sha256sum "$2" | cut -c1-64)" ]; }
grep -q "TEST SCORE221 PASSES" "$S/test_score221.log" 2> /dev/null || { echo "test_score221.py has not passed"; exit 1; }
need="bank_n4_96/manifest.csv stage156/work/inputs.npz stage105/anchors.csv stage218/score.json"
need="$need stage138/freesurfer.csv stage144/ae96/trained.npz stage144/ae96/untrained.npz"
for s in 42 1 2; do need="$need stage218/exports/s${s}_160k.npz stage216/exports/s${s}_80k.npz"; done
for split in train val test; do
    need="$need bank_n4_96/${split}_ids.npy"
done
for s in 42 1 2; do need="$need stage131/exports/adni_n4_96_codebatch_predict1_c20_20k_j3_s$s.npz"; done
missing=$(remote "cd $A && for f in $need; do test -s \$f || echo \$f; done")
[ -z "$missing" ] || { echo "missing on the cluster: $missing"; exit 1; }
same "$R/stage156/crops_anat.npz" "$D/causal/stage156/crops_anat.npz" || { echo "stage156/crops_anat.npz differs"; exit 1; }
for m in region_adni crop_gate read_map adni_anchors adni_audit shared_measures name_content code_to_code; do
    there=$(remote "sha256sum $R/stage156/$m.py" | cut -c1-64)
    # region_adni.py: the cluster keeps its 8 Dec 11:17 copy (b17ff8214bdd); it differs from the PC's only in
    # adni_score and part D's verdicts, which score221.py does not call (stages 179, 190, 198 and 199's NOTES)
    [ "$m" = region_adni ] && [ "$there" = b17ff8214bdd037bc311cacd66c270dc9f20e8aeb254188f768ba0b30bac49f6 ] && continue
    [ "$(sha256sum $D/causal/stage156/$m.py | cut -c1-64)" = "$there" ] \
        || { echo "stage156/$m.py differs between the machines"; exit 1; }
done
same "$R/stage179/score179.py" "$D/causal/stage179/score179.py" || { echo "stage179/score179.py differs"; exit 1; }
# the width code (A1) runs from the PC's copies in stage221/ (copied below); the cluster keeps stage 90's older copies in
# stage90/, and the lpips shim the repo's training package imports must be there
remote "test -f $REPO/out/regional_pilot_20261028/shim/lpips/__init__.py" || { echo "the lpips shim is missing"; exit 1; }
jobs=$(remote "runai training standard list --project nglazman --page-size 200 2>&1") \
    || { echo "runai cannot list jobs (log in on $HOST with runai login?):"; echo "$jobs" | tail -3; exit 1; }
! grep -qw "burden-s221" <<< "$jobs" || { echo "a burden-s221 job already exists"; exit 1; }
! remote "test -e $A/stage221/score.json" || { echo "adni/stage221/score.json already exists"; exit 1; }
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
run remote "mkdir -p $R/stage221"
for f in score221.py job_s221.sh; do copy "$S/$f" "stage221/$f"; done
for m in adni_width chart_check pool_check holds own_directions compress_code code_audit warm batch_price bank; do copy "$D/$m.py" "stage221/$m.py"; done
cmd="cd $REPO && bash $D/stage221/job_s221.sh >> $D/logs/stage221.log 2>&1"
run remote "runai training standard submit burden-s221 --project nglazman \
    --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm --cpu-core-request 32 --cpu-core-limit 32 \
    --cpu-memory-request 32G --cpu-memory-limit 64G --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"$cmd\""
[ "${DRY:-0}" = 1 ] && echo "dry run: nothing copied or submitted" || echo "submitted burden-s221 (log $D/logs/stage221.log)"
if [ "${DRY:-0}" != 1 ]; then
    mkdir -p "$S/run"; setsid nohup bash "$S/wait_s221.sh" >> "$S/run/wait.log" 2>&1 < /dev/null &
    echo "wait_s221.sh started (PID in $S/run/wait.pid)"
fi
