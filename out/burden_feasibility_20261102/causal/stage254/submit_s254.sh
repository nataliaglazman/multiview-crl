#!/bin/bash
# Stage 254's job (rules in causal/stage254/NOTES.md): one CPU-only Run:ai job, burden-s254, running job_s254.sh, then
# wait_s254.sh, which copies back score.json, rules.txt and the log. Submitted only with the user's OK.
# Read-only checks first: test_core254.py and test_score254.py passed and the margins are in NOTES.md; stage 234's and
# 235's score.json and stage 212's parcel maps on the cluster are the PC's; every input exists (both banks, stage 156's
# subject inputs); the modules the job imports (stage 156's, region_adni.py as the cluster's recorded copy as for stages
# 223, 227, 235 and 243; stages 179, 212, 213, 223, 234 and 235's) are the PC's; no burden-s254 job and no results in
# adni/stage254 yet. Then it copies core254.py, score254.py and job_s254.sh into stage254/ (checksums
# checked), submits and starts wait_s254.sh. No ADNI data moves. DRY=1: checks only.
set -euo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
S=$D/causal/stage254
HOST=aicheadnode
REPO=/nfs/home/nglazman/crl-2/multiview-crl
R=$REPO/$D
A=$R/adni
JOB=${JOB:-burden-s254}
LOG=stage254${JOB#burden-s254}.log  # one log per job name
run() { if [ "${DRY:-0}" = 1 ]; then echo "+ $*"; else "$@"; fi; }
remote() { ssh -o BatchMode=yes "$HOST" "$@"; }
same() { [ "$(remote "sha256sum $1" | cut -c1-64)" = "$(sha256sum "$2" | cut -c1-64)" ]; }
grep -q "^all pass" "$S/test_core254.log" 2> /dev/null || { echo "test_core254.py has not passed"; exit 1; }
grep -q "TEST SCORE254 PASSES" "$S/test_score254.log" 2> /dev/null || { echo "test_score254.py has not passed"; exit 1; }
for f in core254.py score254.py test_score254.py; do
    [ "$S/test_score254.log" -nt "$S/$f" ] || { echo "$f is newer than its test log"; exit 1; }
done
grep -q "^#### The margins" "$S/NOTES.md" || { echo "NOTES.md holds no margin section"; exit 1; }
same "$A/stage235/score.json" "$D/causal/stage235/run/score.json" || { echo "the cluster's stage 235 score.json differs"; exit 1; }
same "$A/stage234/score.json" "$D/causal/stage234/run/score.json" || { echo "the cluster's stage 234 score.json differs"; exit 1; }
same "$A/stage212/parcels212.npz" "$D/causal/stage212/run/parcels212.npz" || { echo "the cluster's parcel maps differ"; exit 1; }
need="bank_n4_96/manifest.csv bank_n4_96/bank_meta.json bank_n4_96_coreg/bank_meta.json stage156/work/inputs.npz"
need="$need stage105/anchors.csv stage138/freesurfer.csv stage144/ae96/trained.npz stage144/ae96/untrained.npz"
for bank in bank_n4_96 bank_n4_96_coreg; do
    for split in train val test; do
        for k in t1 flair ids; do need="$need $bank/${split}_$k.npy"; done
    done
done
for s in 42 1 2; do
    need="$need stage131/exports/adni_n4_96_codebatch_predict1_c20_20k_j3_s$s.npz"
done
missing=$(remote "cd $A && for f in $need; do test -s \$f || echo \$f; done; for d in stage156/floors stage150; do test -d \$d || echo \$d; done")
[ -z "$missing" ] || { echo "missing on the cluster: $missing"; exit 1; }
for m in region_adni crop_gate read_map adni_anchors adni_audit shared_measures name_content code_to_code; do
    there=$(remote "sha256sum $R/stage156/$m.py" | cut -c1-64)
    # region_adni.py: the cluster keeps its 8 Dec 11:17 copy (b17ff8214bdd), as for stages 223, 227, 235 and 243
    [ "$m" = region_adni ] && [ "$there" = b17ff8214bdd037bc311cacd66c270dc9f20e8aeb254188f768ba0b30bac49f6 ] && continue
    [ "$(sha256sum $D/causal/stage156/$m.py | cut -c1-64)" = "$there" ] \
        || { echo "stage156/$m.py differs between the machines"; exit 1; }
done
for m in stage179/score179 stage212/score212 stage213/score213 stage223/score223 stage234/score234 stage235/core235; do
    same "$R/$m.py" "$D/causal/$m.py" || { echo "$m.py differs between the machines"; exit 1; }
done
jobs=$(remote "runai training standard list --project nglazman --page-size 200 2>&1") \
    || { echo "runai cannot list jobs (log in on $HOST with runai login?):"; echo "$jobs" | tail -3; exit 1; }
! grep -qE "(^|[[:space:]])$JOB([[:space:]]|$)" <<< "$jobs" || { echo "a $JOB job already exists"; exit 1; }
! remote "test -e $A/stage254/score.json -o -e $A/stage254/rules.txt" || { echo "adni/stage254 holds results"; exit 1; }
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
run remote "mkdir -p $R/stage254"
for f in core254.py score254.py job_s254.sh; do copy "$S/$f" "stage254/$f"; done
! remote "test -e $R/logs/$LOG" || { echo "logs/$LOG already exists"; exit 1; }
cmd="cd $REPO && bash $D/stage254/job_s254.sh >> $D/logs/$LOG 2>&1"
run remote "runai training standard submit $JOB --project nglazman \
    --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm \
    --cpu-core-request 32 --cpu-core-limit 32 --cpu-memory-request 64G --cpu-memory-limit 128G \
    --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"$cmd\""
if [ "${DRY:-0}" = 1 ]; then
    echo "dry run: nothing copied or submitted"
else
    echo "submitted $JOB"
    mkdir -p "$S/run"; JOB=$JOB setsid nohup bash "$S/wait_s254.sh" >> "$S/run/wait.log" 2>&1 < /dev/null &
    echo "wait_s254.sh started (PID in $S/run/wait.pid)"
fi
