#!/bin/bash
# Stage 247's job (rules in causal/stage247/NOTES.md): one CPU-only Run:ai job, burden-s247, with the user's OK ("sure",
# 17 Dec, to "Should I set it up?" for reading each box's 2 mm part and 1 mm-only part together). Read-only checks first:
# test_score247.py passed on stand-ins; stage 245's score.json and stage 212's parcel maps on the cluster are the PC's;
# every input exists (both banks' ids and metadata, the 1 mm bank's scans, stage 156's subject inputs); the modules the
# job imports (stage 156's, region_adni.py as the cluster's recorded copy as for stages 190, 235, 243 and 245; stages
# 179, 190, 212, 213, 223, 235, 243 and 245's scorers; adni_bank.py) are the PC's; no burden-s247 job, no adni/stage247
# and no logs/stage247.log yet. Then it copies score247.py and job_s247.sh into stage247/ (checksums checked), submits,
# and starts wait_s247.sh. No ADNI data moves. DRY=1: checks only.
set -euo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
S=$D/causal/stage247
HOST=aicheadnode
REPO=/nfs/home/nglazman/crl-2/multiview-crl
R=$REPO/$D
A=$R/adni
run() { if [ "${DRY:-0}" = 1 ]; then echo "+ $*"; else "$@"; fi; }
remote() { ssh -o BatchMode=yes "$HOST" "$@"; }
same() { [ "$(remote "sha256sum $1" | cut -c1-64)" = "$(sha256sum "$2" | cut -c1-64)" ]; }
grep -q "TEST SCORE247 PASSES" "$S/test_score247.log" 2> /dev/null || { echo "test_score247.py has not passed"; exit 1; }
same "$A/stage245/score.json" "$D/causal/stage245/run/score.json" || { echo "the cluster's stage 245 score.json differs"; exit 1; }
same "$A/stage212/parcels212.npz" "$D/causal/stage212/run/parcels212.npz" || { echo "the cluster's parcel maps differ"; exit 1; }
need="bank_n4_96/manifest.csv bank_n4_96/bank_meta.json bank_n4_192/bank_meta.json stage156/work/inputs.npz"
need="$need stage105/anchors.csv stage138/freesurfer.csv stage144/ae96/trained.npz stage144/ae96/untrained.npz"
for split in train val test; do
    need="$need bank_n4_96/${split}_ids.npy bank_n4_192/${split}_ids.npy bank_n4_192/${split}_t1.npy bank_n4_192/${split}_flair.npy"
done
for s in 42 1 2; do need="$need stage131/exports/adni_n4_96_codebatch_predict1_c20_20k_j3_s$s.npz"; done
missing=$(remote "cd $A && for f in $need; do test -s \$f || echo \$f; done; for d in stage156/floors stage150; do test -d \$d || echo \$d; done")
[ -z "$missing" ] || { echo "missing on the cluster: $missing"; exit 1; }
for m in region_adni crop_gate read_map adni_anchors adni_audit shared_measures name_content code_to_code; do
    there=$(remote "sha256sum $R/stage156/$m.py" | cut -c1-64)
    # region_adni.py: the cluster keeps its 8 Dec 11:17 copy (b17ff8214bdd), as for stages 190, 223, 227, 235, 238, 243 and 245
    [ "$m" = region_adni ] && [ "$there" = b17ff8214bdd037bc311cacd66c270dc9f20e8aeb254188f768ba0b30bac49f6 ] && continue
    [ "$(sha256sum $D/causal/stage156/$m.py | cut -c1-64)" = "$there" ] \
        || { echo "stage156/$m.py differs between the machines"; exit 1; }
done
for m in stage179/score179 stage190/score190 stage212/score212 stage213/score213 stage223/score223 stage235/core235 \
         stage235/score235 stage243/score243 stage245/score245; do
    same "$R/$m.py" "$D/causal/$m.py" || { echo "$m.py differs between the machines"; exit 1; }
done
same "$R/adni_bank.py" "$D/adni_bank.py" || { echo "adni_bank.py differs between the machines"; exit 1; }
jobs=$(remote "runai training standard list --project nglazman --page-size 200 2>&1") \
    || { echo "runai cannot list jobs (log in on $HOST with runai login?):"; echo "$jobs" | tail -3; exit 1; }
! grep -qw "burden-s247" <<< "$jobs" || { echo "a burden-s247 job already exists"; exit 1; }
! remote "test -e $A/stage247" || { echo "adni/stage247 already exists"; exit 1; }
! remote "test -e $R/logs/stage247.log" || { echo "logs/stage247.log already exists"; exit 1; }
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
run remote "mkdir -p $R/stage247"
for f in score247.py job_s247.sh; do copy "$S/$f" "stage247/$f"; done
cmd="cd $REPO && bash $D/stage247/job_s247.sh >> $D/logs/stage247.log 2>&1"
run remote "runai training standard submit burden-s247 --project nglazman \
    --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm \
    --cpu-core-request 32 --cpu-core-limit 32 --cpu-memory-request 64G --cpu-memory-limit 128G \
    --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"$cmd\""
[ "${DRY:-0}" = 1 ] && { echo "dry run: nothing copied or submitted"; exit 0; }
echo "submitted burden-s247"
mkdir -p "$S/run"; setsid nohup bash "$S/wait_s247.sh" >> "$S/run/wait.log" 2>&1 < /dev/null &
echo "wait_s247.sh started (PID in $S/run/wait.pid)"
