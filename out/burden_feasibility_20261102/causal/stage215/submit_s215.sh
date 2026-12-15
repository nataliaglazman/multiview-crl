#!/bin/bash
# Stage 215's jobs (rules in causal/stage215/NOTES.md): three Run:ai GPU jobs (any GPU), burden-s215-s42, -s1 and -s2,
# each continuing stage 213's run of its seed from step 20,000 to 40,000, then wait_s215.sh, which submits the CPU
# scoring job burden-s215-score once all three are DONE. Run on the user's instruction ("let's continue the ADNI
# training to see if it improves"). Read-only checks first, as stage 213's submit_s213.sh, plus: stage 213's finished
# runs (model.pt, config.json, DONE) and trained exports exist on the cluster, and its box_infonce.py and score213.py
# there are the PC's. Then it copies box_continue.py, the two job scripts and the stage 212 score.json copy into
# stage215/, and the shared scorer score_codes.py into stage214/ (checksums checked), submits, and starts
# wait_s215.sh. Stage 213's runs are only read. No ADNI data moves. DRY=1: checks only.
set -euo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
S=$D/causal/stage215
HOST=aicheadnode
REPO=/nfs/home/nglazman/crl-2/multiview-crl
R=$REPO/$D
A=$R/adni
SEEDS="42 1 2"
run() { if [ "${DRY:-0}" = 1 ]; then echo "+ $*"; else "$@"; fi; }
remote() { ssh -o BatchMode=yes "$HOST" "$@"; }
same() { [ "$(remote "sha256sum $1" | cut -c1-64)" = "$(sha256sum "$2" | cut -c1-64)" ]; }
grep -q "TEST BOX_CONTINUE PASSES" "$S/test_box_continue.log" 2> /dev/null || { echo "test_box_continue.py has not passed"; exit 1; }
grep -q "TEST SCORE_CODES PASSES" "$D/causal/stage214/test_score_codes.log" 2> /dev/null || { echo "test_score_codes.py has not passed"; exit 1; }
cmp -s "$S/stage212_score.json" "$D/causal/stage212/run/score.json" || { echo "stage212_score.json is not stage 212's"; exit 1; }
! grep -qE '[0-9]{3}_S_[0-9]{3,5}' "$S/stage212_score.json" || { echo "stage212_score.json holds a subject ID"; exit 1; }
need="bank_n4_96/manifest.csv stage156/work/inputs.npz stage105/anchors.csv stage138/freesurfer.csv"
need="$need stage144/ae96/trained.npz stage144/ae96/untrained.npz stage212/score.json stage212/parcels212.npz"
for split in train val test; do
    for k in t1 flair ids; do need="$need bank_n4_96/${split}_$k.npy"; done
done
for s in 42 1 2; do need="$need stage131/exports/adni_n4_96_codebatch_predict1_c20_20k_j3_s$s.npz"; done
for s in 42 1 2; do need="$need stage213/exports/s${s}_trained.npz stage213/runs/s$s/model.pt stage213/runs/s$s/config.json stage213/runs/s$s/DONE"; done
missing=$(remote "cd $A && for f in $need; do test -s \$f || echo \$f; done")
[ -z "$missing" ] || { echo "missing on the cluster: $missing"; exit 1; }
same "$A/stage212/score.json" "$D/causal/stage212/run/score.json" || { echo "the cluster's stage 212 score.json differs"; exit 1; }
same "$A/stage212/parcels212.npz" "$D/causal/stage212/run/parcels212.npz" || { echo "the cluster's parcel maps differ"; exit 1; }
same "$R/stage156/crops_anat.npz" "$D/causal/stage156/crops_anat.npz" || { echo "stage156/crops_anat.npz differs"; exit 1; }
for m in region_adni crop_gate read_map adni_anchors adni_audit shared_measures name_content code_to_code; do
    there=$(remote "sha256sum $R/stage156/$m.py" | cut -c1-64)
    # region_adni.py: the cluster keeps its 8 Dec 11:17 copy (b17ff8214bdd); it differs from the PC's only in
    # adni_score and part D's verdicts, which score_codes.py does not call (stages 179, 190, 198 and 199's NOTES)
    [ "$m" = region_adni ] && [ "$there" = b17ff8214bdd037bc311cacd66c270dc9f20e8aeb254188f768ba0b30bac49f6 ] && continue
    [ "$(sha256sum $D/causal/stage156/$m.py | cut -c1-64)" = "$there" ] \
        || { echo "stage156/$m.py differs between the machines"; exit 1; }
done
same "$R/stage179/score179.py" "$D/causal/stage179/score179.py" || { echo "stage179/score179.py differs"; exit 1; }
same "$R/stage212/score212.py" "$D/causal/stage212/score212.py" || { echo "stage212/score212.py differs"; exit 1; }
for m in box_infonce score213; do
    same "$R/stage213/$m.py" "$D/causal/stage213/$m.py" || { echo "stage213/$m.py differs"; exit 1; }
done
jobs=$(remote "runai training standard list --project nglazman --page-size 200 2>&1") \
    || { echo "runai cannot list jobs (log in on $HOST with runai login?):"; echo "$jobs" | tail -3; exit 1; }
! grep -q "burden-s215" <<< "$jobs" || { echo "a burden-s215 job already exists"; exit 1; }
! remote "test -e $A/stage215" || { echo "adni/stage215 already exists"; exit 1; }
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
run remote "mkdir -p $R/stage215 $R/stage214"
for f in box_continue.py job_train215.sh job_score215.sh stage212_score.json; do copy "$S/$f" "stage215/$f"; done
copy "$D/causal/stage214/score_codes.py" stage214/score_codes.py
for seed in $SEEDS; do
    cmd="cd $REPO && bash $D/stage215/job_train215.sh $seed >> $D/logs/stage215_s$seed.log 2>&1"
    run remote "runai training standard submit burden-s215-s$seed --project nglazman \
        --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm \
        --gpu-devices-request 1 --cpu-core-request 8 --cpu-core-limit 16 \
        --cpu-memory-request 32G --cpu-memory-limit 64G \
        --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"$cmd\""
done
[ "${DRY:-0}" = 1 ] && echo "dry run: nothing copied or submitted" || echo "submitted burden-s215-s42, -s1, -s2"
if [ "${DRY:-0}" != 1 ]; then
    mkdir -p "$S/run"; setsid nohup bash "$S/wait_s215.sh" >> "$S/run/wait.log" 2>&1 < /dev/null &
    echo "wait_s215.sh started (PID in $S/run/wait.pid)"
fi
