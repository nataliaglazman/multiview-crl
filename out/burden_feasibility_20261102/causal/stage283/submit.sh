#!/bin/bash
# Stage 283 (rules in causal/stage283/NOTES.md): submits the training to CREATE. Run only with the user's OK.
#   bash causal/stage283/submit.sh smoke    one short job: bank L, 9 units, seed 6, 200 steps (its names end in _smoke)
#   bash causal/stage283/submit.sh train    the real jobs, ten seeds each on one A100: 9 units and 11 units on every
#                                           bank whose gates passed (s283-h-9, s283-h-11, s283-l-9, s283-l-11)
# Stage 279's submit.sh with the names and widths changed and without its main-bank arm.
# Read-only checks come first: this stage's tests passed; the banks' gates passed on the PC; CREATE's trainer, wrapper
# and reference flags are the recipe's; each bank is on CREATE with its checksums confirmed (create/copy_banks.sh
# writes READY283.json); the run names are new on both machines; no s283 job is queued. Then it copies job.sbatch into
# CREATE's untracked stage283/ folder (checksum checked; an existing copy must match) and submits.
# DRY=1 makes every check and prints the copy and the submissions in place of doing them.
set -euo pipefail
cd "$(dirname "$0")/../../../.."
STEP=${1:-}
case "$STEP" in smoke | train) ;; *) echo "usage: submit.sh smoke|train"; exit 1 ;; esac
D=out/burden_feasibility_20261102
S=$D/causal/stage283
PY=${PY:-$HOME/miniconda3/envs/monai_env/bin/python}
CM=/run/user/$(id -u)/cm-create
T=/scratch/users/k24058220/crl-2/multiview-crl
R=$T/$D
WARM_SHA=69506dc923872e8d2d40646a5eb041ed1a19ff5a1449106d24663c2f247743cd
RUNS='fixedpos_s283(h|l)_abl_codebatch_predict1_c(9|11)_20k_a100_s([6-9]|1[0-5])(\.log)?$'
[ "$STEP" = smoke ] && RUNS='fixedpos_s283l_abl_codebatch_predict1_c9_20k_a100_s6_smoke(\.log)?$'
run() { if [ "${DRY:-0}" = 1 ]; then echo "+ $*"; else "$@"; fi; }
remote() { ssh -o BatchMode=yes -o ConnectTimeout=30 -o ControlPath="$CM" create "$@"; }
stop() { echo "STOP: $1"; exit 1; }

for log in tests.log tests_score.log; do
    grep -q '^OK' "$S/$log" 2> /dev/null || stop "this stage's tests have not passed ($log)"
done
[ -s "$S/gates.json" ] || stop "no gates.json: the banks' gates have not been read (gates283.py)"
passed=$("$PY" -I -c "import json; print(' '.join(k for k, v in json.load(open('$S/gates.json')).items() if v['passes'] and k in ('h', 'l')))")
[ -n "$passed" ] || stop "no bank passed its gates"
echo "banks whose gates passed: $passed"
remote true || stop "CREATE cannot be reached through $CM (log in again: ssh create, and approve at the portal)"
there=$(remote "sha256sum $R/warm.py" | cut -c1-64)
[ "$there" = "$WARM_SHA" ] || stop "CREATE's tracked warm.py is not the recipe's (${there:0:12})"
remote "grep -q THREADS $R/runai_warm.sh" || stop "CREATE's runai_warm.sh is missing or takes no THREADS"
[ "$(remote "sha256sum $R/reference/flags.txt" | cut -c1-64)" = "$(sha256sum "$D/reference/flags.txt" | cut -c1-64)" ] \
    || stop "reference/flags.txt differs between the machines"
if [ "$STEP" = smoke ]; then arms="l:9"; else
    arms=""
    for letter in $passed; do arms="$arms $letter:9 $letter:11"; done
fi
for arm in $arms; do
    letter=${arm%%:*}
    grep -qw "$letter" <<< "$passed" || stop "bank $letter has not passed its gates"
    if remote "test -s $R/bank_causal_nofield_fixedpos_s283$letter/READY283.json"; then continue; fi
    [ "${DRY:-0}" = 1 ] || stop "bank $letter is not on CREATE with its checksums confirmed: run create/copy_banks.sh $letter"
    echo "NOTE: bank $letter is not on CREATE yet, so a real run would stop here"
done
# listed first, then searched: under pipefail, grep -q ending a pipe early would hide a match
names_here=$(ls "$D/runs" "$D/logs")
names_there=$(remote "ls $R/runs $R/logs")
! grep -qE "$RUNS" <<< "$names_here" || stop "a stage 283 run or log of this step already exists on the PC"
! grep -qE "$RUNS" <<< "$names_there" || stop "a stage 283 run or log of this step already exists on CREATE"
queue=$(remote "squeue -u \$USER -h -o %j")
! grep -q '^s283' <<< "$queue" || stop "a stage 283 job is already queued or running on CREATE"
echo "checks passed: trainer ${WARM_SHA:0:12}; arms:$(printf ' %s' $arms)"

run remote "mkdir -p $R/stage283"
here=$(sha256sum "$S/create/job.sbatch" | cut -c1-64)
there=$(remote "sha256sum $R/stage283/job.sbatch 2> /dev/null || true" | cut -c1-64)
if [ "$there" = "$here" ]; then
    echo "stage283/job.sbatch already matches (${here:0:12})"
else
    [ -z "$there" ] || stop "$R/stage283/job.sbatch exists and differs"
    run scp -q -o BatchMode=yes -o ControlPath="$CM" "$S/create/job.sbatch" "create:$R/stage283/job.sbatch"
    if [ "${DRY:-0}" != 1 ]; then
        [ "$(remote "sha256sum $R/stage283/job.sbatch" | cut -c1-64)" = "$here" ] || stop "checksum differs for job.sbatch"
        echo "copied stage283/job.sbatch (${here:0:12})"
    fi
fi
for arm in $arms; do
    letter=${arm%%:*} units=${arm##*:}
    if [ "$STEP" = smoke ]; then
        run remote "sbatch --job-name=s283-smoke --time=00:40:00 --cpus-per-task=4 --mem=32G \
            --export=ALL,LETTER=$letter,UNITS=$units,SEEDS=6,STEPS=200,EVERY=100,NAME_TAG=_smoke $R/stage283/job.sbatch"
    else
        run remote "sbatch --job-name=s283-$letter-$units --export=ALL,LETTER=$letter,UNITS=$units $R/stage283/job.sbatch"
    fi
done
[ "${DRY:-0}" = 1 ] && { echo "dry run: nothing was copied or submitted"; exit 0; }
echo "submitted. Next: bash $S/wait.sh"
