#!/bin/bash
# Stage 258's job (rules in causal/stage258/NOTES.md): one CPU-only Run:ai job, burden-s258. Run only with the user's
# OK. Read-only checks first: test_swap258.py passed on stand-ins; the modules the job imports are the PC's (stage 248's
# overlap248.py, stage 220's trainer copy f7e9b6412679, code_audit.py, data/cluster_batches.py,
# training/main_conv_synthetic.py, training/encoder_args.py, batch_price.py, reference/flags.txt,
# eval/adni/encoder_modality_gap.py); every input exists (stage 220's CV checkpoints at 2,000-20,000, stage 131's final
# checkpoints, bank_n4_96's training images, stage 248's score.json); no burden-s258 job, no adni/stage258 and no
# logs/stage258.log yet. Then it copies swap258.py and job_s258.sh into stage258/ (checksums checked), submits, and
# starts wait_s258.sh. No ADNI data moves. DRY=1: checks only.
set -euo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
S=$D/causal/stage258
HOST=aicheadnode
REPO=/nfs/home/nglazman/crl-2/multiview-crl
R=$REPO/$D
A=$R/adni
run() { if [ "${DRY:-0}" = 1 ]; then echo "+ $*"; else "$@"; fi; }
remote() { ssh -o BatchMode=yes "$HOST" "$@"; }
same() { [ "$(remote "sha256sum $1" | cut -c1-64)" = "$(sha256sum "$2" | cut -c1-64)" ]; }
grep -q "TEST SWAP258 PASSES" "$S/test_swap258.log" 2> /dev/null || { echo "test_swap258.py has not passed"; exit 1; }
[ "$(sha256sum $D/causal/stage220/warm.py | cut -c1-12)" = f7e9b6412679 ] || { echo "the PC's stage 220 copy is not f7e9b6412679"; exit 1; }
same "$R/stage220/warm.py" "$D/causal/stage220/warm.py" || { echo "the cluster's stage220/warm.py differs"; exit 1; }
same "$R/stage248/overlap248.py" "$D/causal/stage248/overlap248.py" || { echo "the cluster's stage248/overlap248.py differs"; exit 1; }
for f in $D/code_audit.py $D/batch_price.py $D/reference/flags.txt data/cluster_batches.py \
         training/main_conv_synthetic.py training/encoder_args.py eval/adni/encoder_modality_gap.py; do
    same "$REPO/$f" "$f" || { echo "$f differs between the machines"; exit 1; }
done
need="stage248/score.json"
for s in 42 1 2; do
    run=adni_n4_96_codebatch_predict1_c20_20k_j3_v100_s$s
    for t in 02000 04000 06000 08000 10000 12000 14000 16000 18000 20000; do need="$need runs/$run/model_$t.pt"; done
    need="$need runs/$run/report.json"
    run=adni_n4_96_codebatch_predict1_c20_20k_j3_s$s
    need="$need runs/$run/model.pt runs/$run/report.json"
done
for k in t1 flair t1_res flair_res ids; do need="$need bank_n4_96/train_$k.npy"; done
missing=$(remote "cd $A && for f in $need; do test -s \$f || echo \$f; done")
[ -z "$missing" ] || { echo "missing on the cluster: $missing"; exit 1; }
jobs=$(remote "runai training standard list --project nglazman --page-size 200 2>&1") \
    || { echo "runai cannot list jobs (log in on $HOST with runai login?):"; echo "$jobs" | tail -3; exit 1; }
! grep -qw "burden-s258" <<< "$jobs" || { echo "a burden-s258 job already exists"; exit 1; }
! remote "test -e $A/stage258" || { echo "adni/stage258 already exists"; exit 1; }
! remote "test -e $R/logs/stage258.log" || { echo "logs/stage258.log already exists"; exit 1; }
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
run remote "mkdir -p $R/stage258"
for f in swap258.py job_s258.sh; do copy "$S/$f" "stage258/$f"; done
cmd="cd $REPO && bash $D/stage258/job_s258.sh >> $D/logs/stage258.log 2>&1"
run remote "runai training standard submit burden-s258 --project nglazman \
    --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm \
    --cpu-core-request 32 --cpu-core-limit 32 --cpu-memory-request 64G --cpu-memory-limit 128G \
    --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"$cmd\""
[ "${DRY:-0}" = 1 ] && { echo "dry run: nothing copied or submitted"; exit 0; }
echo "submitted burden-s258"
mkdir -p "$S/run"; setsid nohup bash "$S/wait_s258.sh" >> "$S/run/wait.log" 2>&1 < /dev/null &
echo "wait_s258.sh started (PID in $S/run/wait.pid)"
