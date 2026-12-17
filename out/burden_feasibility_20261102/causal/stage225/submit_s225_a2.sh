#!/bin/bash
# Stage 225 amendment A2's job (40% coverage; rules in causal/stage225/NOTES.md): one CPU-only Run:ai job, burden-s225a2, submitted only with the
# user's OK. Read-only checks first: test_score225_a2.py passed; stage 218's 160,000-step exports, the 2 mm bank's ids,
# stage 156's work folder and the inputs that rebuild its subjects exist; stage 115's causal-learn wheels exist;
# stage 221's scorer and width code there are the PC's; stage 156's modules and stage 179's scorer are the PC's; no
# burden-s225a2 job and no result exist. Then it copies score225_a2.py and job_s225_a2.sh into stage225/ (checksums checked),
# submits, and starts wait_s225_a2.sh. No ADNI data moves. DRY=1: checks only.
set -euo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
S=$D/causal/stage225
HOST=aicheadnode
REPO=/nfs/home/nglazman/crl-2/multiview-crl
R=$REPO/$D
A=$R/adni
run() { if [ "${DRY:-0}" = 1 ]; then echo "+ $*"; else "$@"; fi; }
remote() { ssh -o BatchMode=yes "$HOST" "$@"; }
same() { [ "$(remote "sha256sum $1" | cut -c1-64)" = "$(sha256sum "$2" | cut -c1-64)" ]; }
grep -q "TEST SCORE225 A2 PASSES" "$S/test_score225_a2.log" 2> /dev/null || { echo "test_score225_a2.py has not passed"; exit 1; }
need="bank_n4_96/manifest.csv stage156/work/inputs.npz stage105/anchors.csv"
need="$need stage138/freesurfer.csv stage144/ae96/trained.npz stage144/ae96/untrained.npz"
for s in 42 1 2; do need="$need stage218/exports/s${s}_160k.npz"; done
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
    # adni_score and part D's verdicts, which score225.py does not call (stages 179, 190, 198 and 199's NOTES)
    [ "$m" = region_adni ] && [ "$there" = b17ff8214bdd037bc311cacd66c270dc9f20e8aeb254188f768ba0b30bac49f6 ] && continue
    [ "$(sha256sum $D/causal/stage156/$m.py | cut -c1-64)" = "$there" ] \
        || { echo "stage156/$m.py differs between the machines"; exit 1; }
done
same "$R/stage179/score179.py" "$D/causal/stage179/score179.py" || { echo "stage179/score179.py differs"; exit 1; }
# stage 221's scorer and the width code it ran, already in the cluster's stage221/; stage 115's offline wheels
for m in adni_width chart_check pool_check holds own_directions compress_code code_audit warm batch_price bank; do
    same "$R/stage221/$m.py" "$D/$m.py" || { echo "stage221/$m.py differs from the PC's $D/$m.py"; exit 1; }
done
same "$R/stage221/score221.py" "$D/causal/stage221/score221.py" || { echo "stage221/score221.py differs"; exit 1; }
remote "ls $R/stage115/wheels/*.whl > /dev/null" || { echo "stage 115's wheels are missing"; exit 1; }
remote "test -f $REPO/out/regional_pilot_20261028/shim/lpips/__init__.py" || { echo "the lpips shim is missing"; exit 1; }
jobs=$(remote "runai training standard list --project nglazman --page-size 200 2>&1") \
    || { echo "runai cannot list jobs (log in on $HOST with runai login?):"; echo "$jobs" | tail -3; exit 1; }
! grep -qw "burden-s225a2" <<< "$jobs" || { echo "a burden-s225a2 job already exists"; exit 1; }
! remote "test -e $A/stage225/score_same303.json" || { echo "adni/stage225/score_same303.json already exists"; exit 1; }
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
run remote "mkdir -p $R/stage225"
for f in score225_a2.py job_s225_a2.sh; do copy "$S/$f" "stage225/$f"; done
cmd="cd $REPO && bash $D/stage225/job_s225_a2.sh >> $D/logs/stage225_a2.log 2>&1"
run remote "runai training standard submit burden-s225a2 --project nglazman \
    --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm --cpu-core-request 32 --cpu-core-limit 32 \
    --cpu-memory-request 32G --cpu-memory-limit 64G --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"$cmd\""
[ "${DRY:-0}" = 1 ] && echo "dry run: nothing copied or submitted" || echo "submitted burden-s225a2 (log $D/logs/stage225_a2.log)"
if [ "${DRY:-0}" != 1 ]; then
    mkdir -p "$S/run_a2"; setsid nohup bash "$S/wait_s225_a2.sh" >> "$S/run_a2/wait.log" 2>&1 < /dev/null &
    echo "wait_s225_a2.sh started (PID in $S/run_a2/wait.pid)"
fi
