#!/bin/bash
# Stage 248's job (rules in causal/stage248/NOTES.md): one CPU-only Run:ai job, burden-s248. Run only with the user's
# OK. Read-only checks first: test_overlap248.py passed on stand-ins; the modules the job imports are the PC's (stage
# 220's trainer copy f7e9b6412679, code_audit.py, data/cluster_batches.py, training/main_conv_synthetic.py,
# training/encoder_args.py, batch_price.py, reference/flags.txt); every input exists (stage 220's CV checkpoints at
# 2,000-20,000, stage 131's final checkpoints, both stages' training logs and exports, bank_n4_96's training and
# validation images); no burden-s248 job, no adni/stage248 and no logs/stage248.log yet. Then it copies overlap248.py
# and job_s248.sh into stage248/ (checksums checked), submits, and starts wait_s248.sh. No ADNI data moves. DRY=1:
# checks only.
set -euo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
S=$D/causal/stage248
HOST=aicheadnode
REPO=/nfs/home/nglazman/crl-2/multiview-crl
R=$REPO/$D
A=$R/adni
run() { if [ "${DRY:-0}" = 1 ]; then echo "+ $*"; else "$@"; fi; }
remote() { ssh -o BatchMode=yes "$HOST" "$@"; }
same() { [ "$(remote "sha256sum $1" | cut -c1-64)" = "$(sha256sum "$2" | cut -c1-64)" ]; }
grep -q "TEST OVERLAP248 PASSES" "$S/test_overlap248.log" 2> /dev/null || { echo "test_overlap248.py has not passed"; exit 1; }
[ "$(sha256sum $D/causal/stage220/warm.py | cut -c1-12)" = f7e9b6412679 ] || { echo "the PC's stage 220 copy is not f7e9b6412679"; exit 1; }
same "$R/stage220/warm.py" "$D/causal/stage220/warm.py" || { echo "the cluster's stage220/warm.py differs"; exit 1; }
for f in $D/code_audit.py $D/batch_price.py $D/reference/flags.txt data/cluster_batches.py \
         training/main_conv_synthetic.py training/encoder_args.py eval/adni/encoder_modality_gap.py; do
    same "$REPO/$f" "$f" || { echo "$f differs between the machines"; exit 1; }
done
need=""
for s in 42 1 2; do
    run=adni_n4_96_codebatch_predict1_c20_20k_j3_v100_s$s
    for t in 02000 04000 06000 08000 10000 12000 14000 16000 18000 20000; do need="$need runs/$run/model_$t.pt"; done
    need="$need runs/$run/report.json logs/$run.log stage220/exports/$run.npz"
    run=adni_n4_96_codebatch_predict1_c20_20k_j3_s$s
    need="$need runs/$run/model.pt runs/$run/report.json logs/$run.log stage131/exports/$run.npz"
done
for split in train val; do
    for k in t1 flair t1_res flair_res ids; do need="$need bank_n4_96/${split}_$k.npy"; done
done
missing=$(remote "cd $A && for f in $need; do test -s \$f || echo \$f; done")
[ -z "$missing" ] || { echo "missing on the cluster: $missing"; exit 1; }
jobs=$(remote "runai training standard list --project nglazman --page-size 200 2>&1") \
    || { echo "runai cannot list jobs (log in on $HOST with runai login?):"; echo "$jobs" | tail -3; exit 1; }
! grep -qw "burden-s248" <<< "$jobs" || { echo "a burden-s248 job already exists"; exit 1; }
! remote "test -e $A/stage248" || { echo "adni/stage248 already exists"; exit 1; }
! remote "test -e $R/logs/stage248.log" || { echo "logs/stage248.log already exists"; exit 1; }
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
run remote "mkdir -p $R/stage248"
for f in overlap248.py job_s248.sh; do copy "$S/$f" "stage248/$f"; done
cmd="cd $REPO && bash $D/stage248/job_s248.sh >> $D/logs/stage248.log 2>&1"
run remote "runai training standard submit burden-s248 --project nglazman \
    --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm \
    --cpu-core-request 32 --cpu-core-limit 32 --cpu-memory-request 64G --cpu-memory-limit 128G \
    --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"$cmd\""
[ "${DRY:-0}" = 1 ] && { echo "dry run: nothing copied or submitted"; exit 0; }
echo "submitted burden-s248"
mkdir -p "$S/run"; setsid nohup bash "$S/wait_s248.sh" >> "$S/run/wait.log" 2>&1 < /dev/null &
echo "wait_s248.sh started (PID in $S/run/wait.pid)"
