#!/bin/bash
# Stage 157 step 3: seed 42 alone, resubmitted on CREATE (the user: "yes let's do it", 10 Dec about 12:05). Seed 42's
# three links (jobs 39163180 / 39163182 / 39163183) all failed on 8 Dec within minutes, before any training, with
# "RuntimeError: No CUDA GPUs are available" on arc-hpc-comp202 (a GPU slot there that SLURM hands out and CUDA cannot
# see; seed 1 trained on another of its GPUs). Seeds 1 and 2 finished and are on Run:ai.
# The same checks and sbatch file as submit_s157c.sh's ONLY=seeds, for seed 42 only, with that node excluded.
# DRY=1 prints the submissions. The running `wait_s157c.sh seeds` watches seed 42 by name and streams its export.
set -euo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
S=$D/causal/stage157
ROOT=${ROOT:-/scratch/users/k24058220/stage157/root}
LINKS=${LINKS:-3}
EXCLUDE=${EXCLUDE:-arc-hpc-comp202}
SEED=42
NAME=adni_n4_192_codebatch_predict1_c20_20k_j6_s$SEED
SHARE="-o BatchMode=yes -o LogLevel=ERROR -o ControlMaster=auto -o ControlPath=$HOME/.ssh/cm-s157-%r@%h:%p -o ControlPersist=24h"
cr() { ssh $SHARE create "$@"; }
share() { ssh $SHARE -O check create 2> /dev/null || ssh $SHARE -fN create; }
share || true
cr "true" || { echo "CREATE's ssh fails: authenticate at https://portal.arc.kcl.ac.uk/mfa/"; exit 1; }
for pair in warm157.py:315be72dabe4 warm.py:69506dc92387 reference/flags.txt:a23eea8a2191 \
    stage90/adni_width.py:04369a9e05ec code_audit.py:c969414df558 stage157/job_s157c.sh:e84cef2f9ab7 \
    stage157/slurm_s157c.sh:8093796ab93b; do
    IFS=: read -r f want <<< "$pair"
    there=$(cr "sha256sum $ROOT/$D/$f 2> /dev/null" | cut -c1-12)
    [ "$there" = "$want" ] || { echo "$f on CREATE is ${there:-missing}, not $want"; exit 1; }
done
[ "$(sha256sum "$S/slurm_s157c.sh" | cut -c1-12)" = 8093796ab93b ] || { echo "the PC's slurm_s157c.sh changed"; exit 1; }
grep -q '"rule": "passes' "$S/out/smoke.json" || { echo "the smoke run did not pass its rule"; exit 1; }
queue=$(cr "squeue -u k24058220 -h -o %j")
! grep -q "^s157-s$SEED\$" <<< "$queue" || { echo "a seed $SEED job is already queued or running"; exit 1; }
cr "! grep -q '^DONE' $ROOT/$D/adni/logs/$NAME.log 2> /dev/null" || { echo "seed $SEED already finished"; exit 1; }
cr "test ! -e $ROOT/$D/adni/stage157/EXPORTED_s$SEED && test ! -e $ROOT/$D/adni/stage157/FAILED_s$SEED" \
    || { echo "a seed $SEED marker exists on CREATE"; exit 1; }
where=$(cr "test -f $ROOT/$D/adni/runs/$NAME/resume.pt && echo resume || echo start")
echo "checks passed; seed $SEED will $where; excluding $EXCLUDE"
after=""
for link in $(seq 1 "$LINKS"); do
    cmd="cd $ROOT/$D/stage157 && sbatch --parsable -J s157-s$SEED --exclude=$EXCLUDE $after -o $ROOT/$D/adni/logs/slurm_s${SEED}_%j.out slurm_s157c.sh $ROOT $SEED"
    if [ "${DRY:-0}" = 1 ]; then echo "+ $cmd"; id="ID$link"; else id=$(cr "$cmd"); fi
    echo "seed $SEED link $link: job $id"
    after="--dependency=afterany:$id"
done
