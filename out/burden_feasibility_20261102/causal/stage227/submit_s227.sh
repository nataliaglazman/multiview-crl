#!/bin/bash
# Stage 227's job (rules in causal/stage227/NOTES.md): one CPU-only Run:ai job, burden-s227, running job_s227.sh, then
# wait_s227.sh, which copies back bank.json, score.json, rules.txt and the log. Submitted only with the user's OK.
# Read-only checks first: both stand-in tests passed; the aligned FLAIRs on the cluster match the PC's (sha256 list)
# and every one has its T1 links; the held-back list on the cluster is the PC's; stage 223's score.json on the cluster
# is the PC's; every input exists; the modules the job imports are the PC's; no burden-s227 job, adni/stage227 or
# adni/bank_n4_96_coreg yet. Then it copies bank227.py, score227.py and job_s227.sh into stage227/ (checksums checked),
# submits and starts wait_s227.sh. DRY=1: checks only.
set -euo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
S=$D/causal/stage227
HOST=aicheadnode
REPO=/nfs/home/nglazman/crl-2/multiview-crl
R=$REPO/$D
A=$R/adni
DATA=/nfs/home/nglazman/data
PCDATA=/data/natalia/ADNI_flair_on_t1
JOB=${JOB:-burden-s227}
LOG=stage227${JOB#burden-s227}.log  # one log per job name
run() { if [ "${DRY:-0}" = 1 ]; then echo "+ $*"; else "$@"; fi; }
remote() { ssh -o BatchMode=yes "$HOST" "$@"; }
same() { [ "$(remote "sha256sum $1" | cut -c1-64)" = "$(sha256sum "$2" | cut -c1-64)" ]; }
grep -q "TEST BANK227 PASSES" "$S/test_bank227.log" 2> /dev/null || { echo "test_bank227.py has not passed"; exit 1; }
grep -q "TEST SCORE227 PASSES" "$S/test_score227.log" 2> /dev/null || { echo "test_score227.py has not passed"; exit 1; }
[ -s "$D/causal/stage223/run/score.json" ] || { echo "stage 223 has no score.json on the PC"; exit 1; }
same "$A/stage223/score.json" "$D/causal/stage223/run/score.json" || { echo "the cluster's stage 223 score.json differs"; exit 1; }
same "$R/stage223/stage156_score.json" "$D/causal/stage156/score.json" || { echo "stage223/stage156_score.json differs"; exit 1; }
same "$DATA/ADNI_flair_on_t1/held_back_A1.txt" "$PCDATA/held_back_A1.txt" || { echo "the held-back list differs"; exit 1; }
n=$(remote "cd $DATA/ADNI_flair_on_t1 && find . -path '*/t2/*FLAIR*' -name '*.nii.gz' ! -name '*_brain_mask*' -type f | wc -l; \
            find . -path '*/t1/*' -type l | wc -l; find . -path '*/t1/*' -xtype l | wc -l")
[ "$(echo $n)" = "1740 3480 0" ] || { echo "the aligned root on the cluster is not as copied: $(echo $n)"; exit 1; }
need="bank_n4_96/manifest.csv bank_n4_96/bank_meta.json stage156/work/inputs.npz stage105/anchors.csv"
need="$need stage138/freesurfer.csv stage144/ae96/trained.npz stage144/ae96/untrained.npz stage212/parcels212.npz"
for split in train val test; do
    for k in t1 flair ids; do need="$need bank_n4_96/${split}_$k.npy"; done
done
for s in 42 1 2; do need="$need stage131/exports/adni_n4_96_codebatch_predict1_c20_20k_j3_s$s.npz stage218/exports/s${s}_160k.npz"; done
missing=$(remote "cd $A && for f in $need; do test -s \$f || echo \$f; done")
[ -z "$missing" ] || { echo "missing on the cluster: $missing"; exit 1; }
same "$A/stage212/parcels212.npz" "$D/causal/stage212/run/parcels212.npz" || { echo "the cluster's parcel maps differ"; exit 1; }
same "$R/stage156/crops_anat.npz" "$D/causal/stage156/crops_anat.npz" || { echo "stage156/crops_anat.npz differs"; exit 1; }
same "$R/adni_bank.py" "$D/adni_bank.py" || { echo "adni_bank.py differs"; exit 1; }
for m in region_adni crop_gate read_map adni_anchors adni_audit shared_measures name_content code_to_code; do
    there=$(remote "sha256sum $R/stage156/$m.py" | cut -c1-64)
    # region_adni.py: the cluster keeps its 8 Dec 11:17 copy (b17ff8214bdd), as for stage 223
    [ "$m" = region_adni ] && [ "$there" = b17ff8214bdd037bc311cacd66c270dc9f20e8aeb254188f768ba0b30bac49f6 ] && continue
    [ "$(sha256sum $D/causal/stage156/$m.py | cut -c1-64)" = "$there" ] \
        || { echo "stage156/$m.py differs between the machines"; exit 1; }
done
same "$R/stage179/score179.py" "$D/causal/stage179/score179.py" || { echo "stage179/score179.py differs"; exit 1; }
same "$R/stage212/score212.py" "$D/causal/stage212/score212.py" || { echo "stage212/score212.py differs"; exit 1; }
same "$R/stage213/score213.py" "$D/causal/stage213/score213.py" || { echo "stage213/score213.py differs"; exit 1; }
same "$R/stage218/score218.py" "$D/causal/stage218/score218.py" || { echo "stage218/score218.py differs"; exit 1; }
same "$R/stage223/score223.py" "$D/causal/stage223/score223.py" || { echo "stage223/score223.py differs"; exit 1; }
jobs=$(remote "runai training standard list --project nglazman --page-size 200 2>&1") \
    || { echo "runai cannot list jobs (log in on $HOST with runai login?):"; echo "$jobs" | tail -3; exit 1; }
! grep -qE "(^|[[:space:]])$JOB([[:space:]]|$)" <<< "$jobs" || { echo "a $JOB job already exists"; exit 1; }
! remote "test -e $A/stage227/score.json -o -e $A/stage227/bank.json" || { echo "adni/stage227 holds results"; exit 1; }
! remote "test -e $A/bank_n4_96_coreg" || { echo "adni/bank_n4_96_coreg already exists"; exit 1; }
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
run remote "mkdir -p $R/stage227"
for f in bank227.py score227.py job_s227.sh; do copy "$S/$f" "stage227/$f"; done
! remote "test -e $R/logs/$LOG" || { echo "logs/$LOG already exists"; exit 1; }
cmd="cd $REPO && bash $D/stage227/job_s227.sh >> $D/logs/$LOG 2>&1"
run remote "runai training standard submit $JOB --project nglazman \
    --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm \
    --cpu-core-request 32 --cpu-core-limit 32 --cpu-memory-request 64G --cpu-memory-limit 128G \
    --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"$cmd\""
if [ "${DRY:-0}" = 1 ]; then
    echo "dry run: nothing copied or submitted"
else
    echo "submitted $JOB"
    mkdir -p "$S/run"; JOB=$JOB setsid nohup bash "$S/wait_s227.sh" >> "$S/run/wait.log" 2>&1 < /dev/null &
    echo "wait_s227.sh started (PID in $S/run/wait.pid)"
fi
