#!/bin/bash
# Stage 238's jobs (rules in causal/stage238/NOTES.md): three Run:ai GPU jobs (any GPU), burden-s238-s42, -s1 and -s2,
# then wait_s238.sh, which submits the CPU scoring job burden-s238-score once all three are DONE. Submitted only with
# the user's OK. Read-only checks first: both test logs pass; stages 213 and 235's score.json and stage 212's parcel
# maps on the cluster are the PC's; every input exists (the 2 mm bank, stage 156's subject inputs, stage 213's exports
# and run logs, stage 218's 160,000-step exports); the modules the scoring job imports (stage 156's, as for stage 235;
# the width rule's copies in stage221/, as for stage 225) and the repo's data/cluster_batches.py are the PC's; no
# burden-s238 job, no adni/stage238 and no stage238 logs yet. Then it copies box_infonce_cb.py, score238.py and the two
# job scripts into stage238/ (checksums checked), submits, and starts wait_s238.sh. No ADNI data moves. DRY=1: checks
# only.
set -euo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
S=$D/causal/stage238
HOST=aicheadnode
REPO=/nfs/home/nglazman/crl-2/multiview-crl
R=$REPO/$D
A=$R/adni
SEEDS="42 1 2"
run() { if [ "${DRY:-0}" = 1 ]; then echo "+ $*"; else "$@"; fi; }
remote() { ssh -o BatchMode=yes "$HOST" "$@"; }
same() { [ "$(remote "sha256sum $1" | cut -c1-64)" = "$(sha256sum "$2" | cut -c1-64)" ]; }
grep -q "TEST BOX_INFONCE_CB PASSES" "$S/test_box_infonce_cb.log" 2> /dev/null || { echo "test_box_infonce_cb.py has not passed"; exit 1; }
grep -q "TEST SCORE238 PASSES" "$S/test_score238.log" 2> /dev/null || { echo "test_score238.py has not passed"; exit 1; }
for k in 213 235; do
    [ -s "$D/causal/stage$k/run/score.json" ] || { echo "stage $k has no score.json on the PC"; exit 1; }
    same "$A/stage$k/score.json" "$D/causal/stage$k/run/score.json" || { echo "the cluster's stage $k score.json differs"; exit 1; }
done
same "$A/stage212/parcels212.npz" "$D/causal/stage212/run/parcels212.npz" || { echo "the cluster's parcel maps differ"; exit 1; }
need="bank_n4_96/manifest.csv bank_n4_96/bank_meta.json stage156/work/inputs.npz stage105/anchors.csv"
need="$need stage138/freesurfer.csv stage144/ae96/trained.npz stage144/ae96/untrained.npz"
for split in train val test; do
    for k in t1 flair ids; do need="$need bank_n4_96/${split}_$k.npy"; done
done
for s in $SEEDS; do
    need="$need stage131/exports/adni_n4_96_codebatch_predict1_c20_20k_j3_s$s.npz"
    need="$need stage213/exports/s${s}_trained.npz stage213/runs/s$s/log.jsonl stage218/exports/s${s}_160k.npz"
done
missing=$(remote "cd $A && for f in $need; do test -s \$f || echo \$f; done")
[ -z "$missing" ] || { echo "missing on the cluster: $missing"; exit 1; }
for m in region_adni crop_gate read_map adni_anchors adni_audit shared_measures name_content code_to_code; do
    there=$(remote "sha256sum $R/stage156/$m.py" | cut -c1-64)
    # region_adni.py: the cluster keeps its 8 Dec 11:17 copy (b17ff8214bdd), as for stages 223, 227 and 235
    [ "$m" = region_adni ] && [ "$there" = b17ff8214bdd037bc311cacd66c270dc9f20e8aeb254188f768ba0b30bac49f6 ] && continue
    [ "$(sha256sum $D/causal/stage156/$m.py | cut -c1-64)" = "$there" ] \
        || { echo "stage156/$m.py differs between the machines"; exit 1; }
done
for m in stage179/score179 stage212/score212 stage218/score218 stage223/score223 stage221/score221 stage225/score225 \
         stage235/core235 stage235/score235; do
    same "$R/$m.py" "$D/causal/$m.py" || { echo "$m.py differs between the machines"; exit 1; }
done
for m in adni_width chart_check pool_check holds own_directions compress_code code_audit warm batch_price bank; do
    same "$R/stage221/$m.py" "$D/$m.py" || { echo "stage221/$m.py differs from the PC's $D/$m.py"; exit 1; }
done
same "$REPO/data/cluster_batches.py" "data/cluster_batches.py" || { echo "the cluster's data/cluster_batches.py differs"; exit 1; }
jobs=$(remote "runai training standard list --project nglazman --page-size 200 2>&1") \
    || { echo "runai cannot list jobs (log in on $HOST with runai login?):"; echo "$jobs" | tail -3; exit 1; }
! grep -q "burden-s238" <<< "$jobs" || { echo "a burden-s238 job already exists"; exit 1; }
! remote "test -e $A/stage238" || { echo "adni/stage238 already exists"; exit 1; }
for f in stage238_s42.log stage238_s1.log stage238_s2.log stage238_score.log; do
    ! remote "test -e $R/logs/$f" || { echo "logs/$f already exists"; exit 1; }
done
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
run remote "mkdir -p $R/stage238"
for f in box_infonce_cb.py score238.py job_train238.sh job_score238.sh; do copy "$S/$f" "stage238/$f"; done
for seed in $SEEDS; do
    cmd="cd $REPO && bash $D/stage238/job_train238.sh $seed >> $D/logs/stage238_s$seed.log 2>&1"
    run remote "runai training standard submit burden-s238-s$seed --project nglazman \
        --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm \
        --gpu-devices-request 1 --cpu-core-request 8 --cpu-core-limit 16 \
        --cpu-memory-request 32G --cpu-memory-limit 64G \
        --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"$cmd\""
done
[ "${DRY:-0}" = 1 ] && echo "dry run: nothing copied or submitted" || echo "submitted burden-s238-s42, -s1, -s2"
if [ "${DRY:-0}" != 1 ]; then
    mkdir -p "$S/run"; setsid nohup bash "$S/wait_s238.sh" >> "$S/run/wait.log" 2>&1 < /dev/null &
    echo "wait_s238.sh started (PID in $S/run/wait.pid)"
fi
