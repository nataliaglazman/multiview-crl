#!/bin/bash
# Stage 157 step 3 on CREATE (rules in HANDOFF section 6). Run on the PC with the user's OK, after transfer_s157.sh
# logged TRANSFER DONE.
#   ONLY=smoke  one job, 200 steps of seed 42 (4 hours' limit), then wait_s157c.sh reads the 90% rule.
#   ONLY=seeds  seeds 42, 1 and 2, each a chain of LINKS jobs (default 3, 48 hours each), every link after the last
#               ends whatever its state; a link resumes the run from resume.pt, or exports a finished run.
# Read-only checks first: CREATE's login, the stage folder with the bank's hashes recorded, the code's pinned files,
# no job of these names in the queue and no output for what is submitted. DRY=1 prints the submissions.
set -euo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
S=$D/causal/stage157
ROOT=${ROOT:-/scratch/users/k24058220/stage157/root}
ONLY=${ONLY:-}
LINKS=${LINKS:-3}
SHARE="-o BatchMode=yes -o LogLevel=ERROR -o ControlMaster=auto -o ControlPath=$HOME/.ssh/cm-s157-%r@%h:%p -o ControlPersist=24h"  # one shared, authenticated connection: CREATE resets quick repeated logins
cr() { ssh $SHARE create "$@"; }
share() { ssh $SHARE -O check create 2> /dev/null || ssh $SHARE -fN create; }  # the master, detached, before any $(...)
share || true
run() { if [ "${DRY:-0}" = 1 ]; then echo "+ $*"; else "$@"; fi; }
case $ONLY in smoke | seeds) ;; *) echo "set ONLY=smoke or ONLY=seeds"; exit 1 ;; esac
cr "true" || { echo "CREATE's ssh fails: authenticate at https://portal.arc.kcl.ac.uk/mfa/"; exit 1; }
[ -s "$S/out/create_bank_sha256.txt" ] || { echo "transfer_s157.sh has not finished the bank"; exit 1; }
[ "$(wc -l < "$S/out/create_bank_sha256.txt")" = 15 ] || { echo "the bank's hash list is not 15 files"; exit 1; }
for pair in warm157.py:315be72dabe4 warm.py:69506dc92387 reference/flags.txt:a23eea8a2191 \
    stage90/adni_width.py:04369a9e05ec code_audit.py:c969414df558 stage157/job_s157c.sh:e84cef2f9ab7; do
    IFS=: read -r f want <<< "$pair"
    there=$(cr "sha256sum $ROOT/$D/$f 2> /dev/null" | cut -c1-12)
    [ "$there" = "$want" ] || { echo "$f on CREATE is ${there:-missing}, not $want"; exit 1; }
done
cr "test -x /users/k24058220/.conda/envs/multiview-env/bin/python" || { echo "multiview-env's python is missing"; exit 1; }
queue=$(cr "squeue -u k24058220 -h -o %j")
! grep -q '^s157-' <<< "$queue" || { echo "a stage 157 job is already queued or running on CREATE"; exit 1; }
run cr "mkdir -p $ROOT/$D/adni/logs"
copy() { # the sbatch file, unless it already matches
    local here there
    here=$(sha256sum "$S/slurm_s157c.sh" | cut -c1-64)
    there=$(cr "sha256sum $ROOT/$D/stage157/slurm_s157c.sh 2> /dev/null || true" | cut -c1-64)
    [ "$here" = "$there" ] && return
    run scp -q $SHARE "$S/slurm_s157c.sh" "create:$ROOT/$D/stage157/slurm_s157c.sh"
}
copy
out() { echo "$ROOT/$D/adni/logs/slurm_$1_%j.out"; }
if [ "$ONLY" = smoke ]; then
    cr "test ! -e $ROOT/$D/adni/stage157/smoke.json && test ! -e $ROOT/$D/adni/runs/adni_n4_192_codebatch_predict1_c20_smoke" \
        || { echo "a smoke output already exists on CREATE"; exit 1; }
    echo "checks passed"
    if [ "${DRY:-0}" = 1 ]; then
        echo "+ sbatch -J s157-smoke --time 04:00:00 -o $(out smoke) slurm_s157c.sh $ROOT smoke"
        exit 0
    fi
    id=$(cr "cd $ROOT/$D/stage157 && sbatch --parsable -J s157-smoke --time 04:00:00 -o $(out smoke) slurm_s157c.sh $ROOT smoke")
    echo "submitted s157-smoke as job $id"
    nohup bash "$S/wait_s157c.sh" smoke > "$S/wait_s157c_smoke.log" 2>&1 &
    echo "wait_s157c.sh is watching (log $S/wait_s157c_smoke.log)"
    exit 0
fi
[ -s "$S/out/smoke.json" ] || { echo "the smoke run has not been read"; exit 1; }
grep -q '"rule": "passes' "$S/out/smoke.json" || { echo "the smoke run did not pass its rule"; exit 1; }
for seed in 42 1 2; do
    cr "! grep -q '^DONE' $ROOT/$D/adni/logs/adni_n4_192_codebatch_predict1_c20_20k_j6_s$seed.log 2> /dev/null" \
        || { echo "seed $seed already finished on CREATE"; exit 1; }
done
echo "checks passed"
for seed in 42 1 2; do
    after=""
    for link in $(seq 1 "$LINKS"); do
        cmd="cd $ROOT/$D/stage157 && sbatch --parsable -J s157-s$seed $after -o $(out "s$seed") slurm_s157c.sh $ROOT $seed"
        if [ "${DRY:-0}" = 1 ]; then echo "+ $cmd"; id="ID$link"; else id=$(cr "$cmd"); fi
        echo "seed $seed link $link: job $id"
        after="--dependency=afterany:$id"
    done
done
if [ "${DRY:-0}" != 1 ]; then
    nohup bash "$S/wait_s157c.sh" seeds > "$S/wait_s157c_seeds.log" 2>&1 &
    echo "wait_s157c.sh is watching (log $S/wait_s157c_seeds.log)"
fi
