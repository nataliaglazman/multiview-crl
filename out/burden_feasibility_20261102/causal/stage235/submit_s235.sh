#!/bin/bash
# Stage 235's job (rules in causal/stage235/NOTES.md): one CPU-only Run:ai job, burden-s235, running job_s235.sh, then
# wait_s235.sh, which copies back score.json, rules.txt and the log. Submitted only with the user's OK.
# Read-only checks first: the stand-in test passed and the simulation finished; stages 212, 213, 218, 223 and 227's
# score.json, stage 156's (as stage223/stage156_score.json), the parcel maps and the anatomical crops on the cluster are
# the PC's; every input exists; the modules the job imports are the PC's; no burden-s235 job and no results in
# adni/stage235 yet. Then it copies core235.py, score235.py and job_s235.sh into stage235/ (checksums checked), submits
# and starts wait_s235.sh. DRY=1: checks only.
set -euo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
S=$D/causal/stage235
HOST=aicheadnode
REPO=/nfs/home/nglazman/crl-2/multiview-crl
R=$REPO/$D
A=$R/adni
JOB=${JOB:-burden-s235}
LOG=stage235${JOB#burden-s235}.log  # one log per job name
run() { if [ "${DRY:-0}" = 1 ]; then echo "+ $*"; else "$@"; fi; }
remote() { ssh -o BatchMode=yes "$HOST" "$@"; }
same() { [ "$(remote "sha256sum $1" | cut -c1-64)" = "$(sha256sum "$2" | cut -c1-64)" ]; }
grep -q "TEST SCORE235 PASSES" "$S/test_score235.log" 2> /dev/null || { echo "test_score235.py has not passed"; exit 1; }
grep -q "SIM DONE" "$S/sim.log" 2> /dev/null || { echo "the simulation has not finished (sim.log)"; exit 1; }
for k in 212 213 218 223 227; do
    [ -s "$D/causal/stage$k/run/score.json" ] || { echo "stage $k has no score.json on the PC"; exit 1; }
    same "$A/stage$k/score.json" "$D/causal/stage$k/run/score.json" || { echo "the cluster's stage $k score.json differs"; exit 1; }
done
same "$R/stage223/stage156_score.json" "$D/causal/stage156/score.json" || { echo "stage223/stage156_score.json differs"; exit 1; }
same "$A/stage212/parcels212.npz" "$D/causal/stage212/run/parcels212.npz" || { echo "the cluster's parcel maps differ"; exit 1; }
same "$R/stage156/crops_anat.npz" "$D/causal/stage156/crops_anat.npz" || { echo "stage156/crops_anat.npz differs"; exit 1; }
need="bank_n4_96/manifest.csv bank_n4_96/bank_meta.json bank_n4_96_coreg/bank_meta.json stage156/work/inputs.npz"
need="$need stage105/anchors.csv stage138/freesurfer.csv stage144/ae96/trained.npz stage144/ae96/untrained.npz"
for bank in bank_n4_96 bank_n4_96_coreg; do
    for split in train val test; do
        for k in t1 flair ids; do need="$need $bank/${split}_$k.npy"; done
    done
done
for s in 42 1 2; do
    need="$need stage131/exports/adni_n4_96_codebatch_predict1_c20_20k_j3_s$s.npz"
    need="$need stage213/exports/s${s}_trained.npz stage218/exports/s${s}_160k.npz"
done
missing=$(remote "cd $A && for f in $need; do test -s \$f || echo \$f; done")
[ -z "$missing" ] || { echo "missing on the cluster: $missing"; exit 1; }
for m in region_adni crop_gate read_map adni_anchors adni_audit shared_measures name_content code_to_code; do
    there=$(remote "sha256sum $R/stage156/$m.py" | cut -c1-64)
    # region_adni.py: the cluster keeps its 8 Dec 11:17 copy (b17ff8214bdd), as for stages 223 and 227
    [ "$m" = region_adni ] && [ "$there" = b17ff8214bdd037bc311cacd66c270dc9f20e8aeb254188f768ba0b30bac49f6 ] && continue
    [ "$(sha256sum $D/causal/stage156/$m.py | cut -c1-64)" = "$there" ] \
        || { echo "stage156/$m.py differs between the machines"; exit 1; }
done
for m in stage179/score179 stage212/score212 stage213/score213 stage218/score218 stage223/score223; do
    same "$R/$m.py" "$D/causal/$m.py" || { echo "$m.py differs between the machines"; exit 1; }
done
jobs=$(remote "runai training standard list --project nglazman --page-size 200 2>&1") \
    || { echo "runai cannot list jobs (log in on $HOST with runai login?):"; echo "$jobs" | tail -3; exit 1; }
! grep -qE "(^|[[:space:]])$JOB([[:space:]]|$)" <<< "$jobs" || { echo "a $JOB job already exists"; exit 1; }
! remote "test -e $A/stage235/score.json -o -e $A/stage235/rules.txt" || { echo "adni/stage235 holds results"; exit 1; }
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
run remote "mkdir -p $R/stage235"
for f in core235.py score235.py job_s235.sh; do copy "$S/$f" "stage235/$f"; done
! remote "test -e $R/logs/$LOG" || { echo "logs/$LOG already exists"; exit 1; }
cmd="cd $REPO && bash $D/stage235/job_s235.sh >> $D/logs/$LOG 2>&1"
run remote "runai training standard submit $JOB --project nglazman \
    --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm \
    --cpu-core-request 32 --cpu-core-limit 32 --cpu-memory-request 64G --cpu-memory-limit 128G \
    --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"$cmd\""
if [ "${DRY:-0}" = 1 ]; then
    echo "dry run: nothing copied or submitted"
else
    echo "submitted $JOB"
    mkdir -p "$S/run"; JOB=$JOB setsid nohup bash "$S/wait_s235.sh" >> "$S/run/wait.log" 2>&1 < /dev/null &
    echo "wait_s235.sh started (PID in $S/run/wait.pid)"
fi
