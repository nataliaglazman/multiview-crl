#!/bin/bash
# Stage 210 on CREATE (rules in causal/stage210/NOTES.md). Run on the PC with the user's OK. Seeds 42, 1 and 2, each a
# chain of LINKS jobs (default 3, 48 hours each); every link after the first starts when the last ends, whatever its
# state, and resumes the run from resume.pt or exports a finished run. Stage 157's submit_s157c.sh (seeds) adapted.
# Read-only checks first: CREATE's login, stage 157's stage folder (the 1 mm bank's 15 arrays at their sizes, the pinned
# code at its checksums), multiview-env's Python, no stage 210 job queued, no output for these runs; and Run:ai's login
# (the exports go there). Then it copies job_s210.sh and slurm_s210.sh into the stage folder's stage210/ (checksums
# compared), submits, and starts wait_s210.sh (its PID in wait.pid). DRY=1 makes the checks and prints the submissions.
set -euo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
S=$D/causal/stage210
ROOT=${ROOT:-/scratch/users/k24058220/stage157/root}
C=$ROOT/$D
R=/nfs/home/nglazman/crl-2/multiview-crl/$D
LINKS=${LINKS:-3}
SEEDS="42 1 2"
SHARE="-o BatchMode=yes -o LogLevel=ERROR -o ControlMaster=auto -o ControlPath=$HOME/.ssh/cm-s157-%r@%h:%p -o ControlPersist=24h"  # one shared, authenticated connection: CREATE resets quick repeated logins
cr() { ssh $SHARE create "$@" < /dev/null; }
share() { ssh $SHARE -O check create 2> /dev/null || ssh $SHARE -fN create; }  # the master, detached, before any $(...)
share || true
ra() { ssh -o BatchMode=yes aicheadnode "$@" < /dev/null; }
run() { if [ "${DRY:-0}" = 1 ]; then echo "+ $*"; else "$@"; fi; }
cr "true" || { echo "CREATE's ssh fails: authenticate at https://portal.arc.kcl.ac.uk/mfa/"; exit 1; }
ra "true" || { echo "Run:ai's head node does not answer"; exit 1; }
for f in train val test; do
    for k in t1 flair t1_res flair_res; do
        want=$( [ $f = train ] && echo 15868625024 || { [ $f = val ] && echo 3892838528 || echo 2208301184; } )
        got=$(cr "stat -c %s $C/adni/bank_n4_192/${f}_$k.npy 2> /dev/null")
        [ "$got" = "$want" ] || { echo "bank_n4_192/${f}_$k.npy on CREATE is ${got:-missing} bytes, not $want"; exit 1; }
    done
    cr "test -s $C/adni/bank_n4_192/${f}_ids.npy" || { echo "bank_n4_192/${f}_ids.npy is missing on CREATE"; exit 1; }
done
echo "the 1 mm bank's 15 arrays are on CREATE at stage 157's sizes"
for pair in warm157.py:315be72dabe4 warm.py:69506dc92387 reference/flags.txt:a23eea8a2191 \
    stage90/adni_width.py:04369a9e05ec code_audit.py:c969414df558; do
    IFS=: read -r f want <<< "$pair"
    there=$(cr "sha256sum $C/$f 2> /dev/null" | cut -c1-12)
    [ "$there" = "$want" ] || { echo "$f on CREATE is ${there:-missing}, not $want"; exit 1; }
done
echo "the pinned code on CREATE is stage 157's"
cr "test -x /users/k24058220/.conda/envs/multiview-env/bin/python" || { echo "multiview-env's python is missing"; exit 1; }
queue=$(cr "squeue -u k24058220 -h -o %j")
! grep -q '^s210-' <<< "$queue" || { echo "a stage 210 job is already queued or running on CREATE"; exit 1; }
for seed in $SEEDS; do
    name=adni_n4_192_codebatch_predict1_c64_20k_j6_s$seed
    cr "test ! -e $C/adni/runs/$name && test ! -e $C/adni/logs/$name.log && test ! -e $C/adni/stage210/EXPORTED_s$seed" \
        || { echo "seed $seed already has output on CREATE"; exit 1; }
done
ra "test ! -e $R/adni/stage210/exports" || { echo "Run:ai already has adni/stage210/exports"; exit 1; }
echo "checks passed"
run cr "mkdir -p $C/stage210 $C/adni/stage210 $C/adni/logs"
for f in job_s210.sh slurm_s210.sh; do
    run scp -q $SHARE "$S/$f" "create:$C/stage210/$f"
    if [ "${DRY:-0}" != 1 ]; then
        here=$(sha256sum "$S/$f" | cut -c1-64)
        there=$(cr "sha256sum $C/stage210/$f" | cut -c1-64)
        [ "$here" = "$there" ] || { echo "$f on CREATE differs from the PC's"; exit 1; }
        echo "$f copied (${here:0:12})"
    fi
done
out() { echo "$C/adni/logs/slurm_s210_$1_%j.out"; }
for seed in $SEEDS; do
    after=""
    for link in $(seq 1 "$LINKS"); do
        cmd="cd $C/stage210 && sbatch --parsable -J s210-s$seed $after -o $(out "s$seed") slurm_s210.sh $ROOT $seed"
        if [ "${DRY:-0}" = 1 ]; then echo "+ $cmd"; id="ID$link"; else id=$(cr "$cmd"); fi
        echo "seed $seed link $link: job $id"
        after="--dependency=afterany:$id"
    done
done
if [ "${DRY:-0}" != 1 ]; then
    nohup bash "$S/wait_s210.sh" > "$S/wait.log" 2>&1 &
    echo $! > "$S/wait.pid"
    echo "wait_s210.sh is watching (PID $(cat "$S/wait.pid"), log $S/wait.log)"
fi
