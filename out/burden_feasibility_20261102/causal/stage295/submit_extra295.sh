#!/bin/bash
# Stage 295, the one more dose the rules place (sulcal x 0.63, bank a63; the fifth amendment in causal/stage295/NOTES.md).
# Run only with the user's OK (22 Dec: "first check that the training was all correct ... and then if that passes build
# and queue the new bank"). The same twenty runs (8 and 10 units, seeds 6-15) go to both clusters under the same names:
#   Run:ai  four jobs of five trainers on one A100 each, burden-s295-a63-{8,10}-{a,b}, by the job script already there
#           (stage295/job.sh = runai/job_resume.sh: stage 301's resumable copy), with --backoff-limit 50, because a stop
#           by the scheduler counts as a failure and a job without that option died at the sixth;
#   CREATE  two jobs of ten trainers, s295-a63-{8,10} (create/job_extra.sbatch), by the recipe's own trainer.
#   bash causal/stage295/submit_extra295.sh runai|create
# Read-only checks come first and stop the script on any difference. DRY=1 makes every check and prints the copy and the
# submissions in place of doing them.
set -euo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
S=$D/causal/stage295
PY=${PY:-$HOME/miniconda3/envs/monai_env/bin/python}
LETTER=a63
CM=/run/user/$(id -u)/cm-create
REPO=/nfs/home/nglazman/crl-2/multiview-crl
RA=$REPO/$D
T=/scratch/users/k24058220/crl-2/multiview-crl
RC=$T/$D
WARM_SHA=69506dc923872e8d2d40646a5eb041ed1a19ff5a1449106d24663c2f247743cd
RUNS="fixedpos_s295${LETTER}_abl_codebatch_predict1_c(8|10)_20k_a100_s([6-9]|1[0-5])(\.log)?\$"
run() { if [ "${DRY:-0}" = 1 ]; then echo "+ $*"; else "$@"; fi; }
ra() { ssh -o BatchMode=yes -o ConnectTimeout=30 aicheadnode "$@"; }
cr() { ssh -o BatchMode=yes -o ConnectTimeout=30 -o ControlPath="$CM" create "$@"; }
stop() { echo "STOP: $1"; exit 1; }
sha() { cut -c1-64; }

where=${1:-}
case "$where" in runai) far=ra R=$RA ;; create) far=cr R=$RC ;; *) stop "name the cluster: runai or create" ;; esac
"$PY" -I -c "import json, sys; sys.exit(0 if json.load(open('$S/gates.json')).get('$LETTER', {}).get('passes') else 1)" \
    || stop "bank $LETTER has not passed its gates (gates.json)"
$far true || stop "$where cannot be reached"
[ "$($far "sha256sum $R/warm.py" | sha)" = "$WARM_SHA" ] || stop "the tracked warm.py on $where is not the recipe's"
[ "$($far "sha256sum $R/runai_warm.sh" | sha)" = "$(sha256sum "$D/runai_warm.sh" | sha)" ] || stop "runai_warm.sh differs on $where"
[ "$($far "sha256sum $R/reference/flags.txt" | sha)" = "$(sha256sum "$D/reference/flags.txt" | sha)" ] || stop "reference/flags.txt differs on $where"
$far "test -s $R/bank_causal_nofield_fixedpos_s295$LETTER/READY295.json" || stop "bank $LETTER is not on $where with its checksums confirmed"
# listed first, then searched: under pipefail, grep -q ending a pipe early would hide a match
names_here=$(ls "$D/runs" "$D/logs")
names_there=$($far "ls $R/runs $R/logs")
! grep -qE "$RUNS" <<< "$names_here" || stop "a run or log of bank $LETTER already exists on the PC"
! grep -qE "$RUNS" <<< "$names_there" || stop "a run or log of bank $LETTER already exists on $where"

if [ "$where" = runai ]; then
    jobs=$(ra "runai training standard list --project nglazman --page-size 300 2>&1") || stop "runai cannot list jobs (runai login on aicheadnode)"
    ! grep -qiE 'authentication failed|token has expired|runai login' <<< "$jobs" || stop "runai is not logged in"
    ! grep -q -- "burden-s295-$LETTER-" <<< "$jobs" || stop "a job of bank $LETTER already exists"
    [ "$(ra "sha256sum $RA/stage295/job.sh" | sha)" = "$(sha256sum "$S/runai/job_resume.sh" | sha)" ] || stop "stage295/job.sh is not job script 2"
    for f in warm.py run_resumable.sh resume301.py; do
        [ "$(ra "sha256sum $RA/stage301/$f" | sha)" = "$(sha256sum "$D/causal/stage301/$f" | sha)" ] || stop "stage301/$f differs on the cluster"
    done
    echo "checks passed on Run:ai: trainer ${WARM_SHA:0:12}, stage 301's copy, job script 2, bank $LETTER; 4 jobs to submit"
    common="--project nglazman --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm"
    common="$common --node-type A100 --gpu-devices-request 1 --cpu-core-request 16 --cpu-core-limit 32 --backoff-limit 50"
    common="$common --cpu-memory-request 64G --cpu-memory-limit 128G --host-path path=/nfs,mount=/nfs,readwrite"
    for units in 8 10; do
        for part in "a 6 7 8 9 10" "b 11 12 13 14 15"; do
            read -r tag seeds <<< "$part"
            cmd="cd $REPO && bash $D/stage295/job.sh $LETTER $units $seeds >> $D/logs/stage295_${LETTER}_${units}_$tag.log 2>&1"
            run ra "runai training standard submit burden-s295-$LETTER-$units-$tag $common --command -- bash -c \"$cmd\""
        done
    done
else
    queue=$(cr "squeue -u \$USER -h -o %j")
    ! grep -q '^s295' <<< "$queue" || stop "a stage 295 job is already queued or running on CREATE"
    here=$(sha256sum "$S/create/job_extra.sbatch" | sha)
    there=$(cr "sha256sum $RC/stage295/job_extra.sbatch 2> /dev/null || true" | sha)
    if [ "$there" != "$here" ]; then
        [ -z "$there" ] || stop "$RC/stage295/job_extra.sbatch exists and differs"
        run scp -q -o BatchMode=yes -o ControlPath="$CM" "$S/create/job_extra.sbatch" "create:$RC/stage295/job_extra.sbatch"
        [ "${DRY:-0}" = 1 ] || [ "$(cr "sha256sum $RC/stage295/job_extra.sbatch" | sha)" = "$here" ] || stop "checksum differs for job_extra.sbatch"
    fi
    echo "checks passed on CREATE: trainer ${WARM_SHA:0:12}, job_extra.sbatch ${here:0:12}, bank $LETTER; 2 jobs to submit"
    for units in 8 10; do
        [ "${DRY:-0}" = 1 ] || echo "would train at $units units: $(cr "cd $T && DRY=1 LETTER=$LETTER UNITS=$units bash $RC/stage295/job_extra.sbatch" | grep -c '^+ THREADS=3') seeds"
        # five hours: stage 295's own ten-trainer jobs took 3 h 00 and 3 h 18; a shorter limit fits more gaps
        run cr "sbatch --time=05:00:00 --job-name=s295-$LETTER-$units --export=ALL,LETTER=$LETTER,UNITS=$units $RC/stage295/job_extra.sbatch"
    done
fi
if [ "${DRY:-0}" = 1 ]; then echo "dry run: nothing was copied or submitted"; else echo "$(date '+%F %T') submitted on $where"; fi
