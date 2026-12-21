#!/bin/bash
# Stage 279 (rules in causal/stage279/NOTES.md): submits the training to CREATE. Run only with the user's OK.
#   bash causal/stage279/submit.sh smoke    one short job: bank S1, 8 units, seed 6, 200 steps (its names end in _smoke)
#   bash causal/stage279/submit.sh train    the real jobs, ten seeds each on one A100: 8 units and 10 units on every
#                                           bank whose gates passed (s279-s1-8, s279-s1-10, ...), and 8 units on the
#                                           main bank itself (s279-m-8; amendment A2's same-cluster reference;
#                                           NO_MAIN=1 leaves it out)
# Read-only checks come first: this stage's tests passed; the banks' gates passed on the PC; CREATE's trainer, wrapper
# and reference flags are the recipe's; each bank is on CREATE with its checksums confirmed (create/copy_banks.sh
# writes READY279.json); the run names are new on both machines; no s279 job is queued. Then it copies job.sbatch into
# CREATE's untracked stage279/ folder (checksum checked; an existing copy must match) and submits.
# DRY=1 makes every check and prints the copy and the submissions in place of doing them.
set -euo pipefail
cd "$(dirname "$0")/../../../.."
STEP=${1:-}
case "$STEP" in smoke | train) ;; *) echo "usage: submit.sh smoke|train"; exit 1 ;; esac
D=out/burden_feasibility_20261102
S=$D/causal/stage279
PY=${PY:-$HOME/miniconda3/envs/monai_env/bin/python}
CM=/run/user/$(id -u)/cm-create
T=/scratch/users/k24058220/crl-2/multiview-crl
R=$T/$D
WARM_SHA=69506dc923872e8d2d40646a5eb041ed1a19ff5a1449106d24663c2f247743cd
RUNS='fixedpos_s279(s1|s2|t|v|m)_abl_codebatch_predict1_c(8|10)_20k_a100_s([6-9]|1[0-5])(\.log)?$'
[ "$STEP" = smoke ] && RUNS='fixedpos_s279s1_abl_codebatch_predict1_c8_20k_a100_s6_smoke(\.log)?$'
run() { if [ "${DRY:-0}" = 1 ]; then echo "+ $*"; else "$@"; fi; }
remote() { ssh -o BatchMode=yes -o ConnectTimeout=30 -o ControlPath="$CM" create "$@"; }
stop() { echo "STOP: $1"; exit 1; }

for log in tests.log tests_score.log; do
    grep -q '^OK' "$S/$log" 2> /dev/null || stop "this stage's tests have not passed ($log)"
done
[ -s "$S/gates.json" ] || stop "no gates.json: the banks' gates have not been read (gates.py)"
passed=$("$PY" -I -c "import json; print(' '.join(k for k, v in json.load(open('$S/gates.json')).items() if v['passes']))")
[ -n "$passed" ] || stop "no bank passed its gates"
echo "banks whose gates passed: $passed"
remote true || stop "CREATE cannot be reached through $CM (log in again: ssh create, and approve at the portal)"
there=$(remote "sha256sum $R/warm.py" | cut -c1-64)
[ "$there" = "$WARM_SHA" ] || stop "CREATE's tracked warm.py is not the recipe's (${there:0:12})"
remote "grep -q THREADS $R/runai_warm.sh" || stop "CREATE's runai_warm.sh is missing or takes no THREADS"
[ "$(remote "sha256sum $R/reference/flags.txt" | cut -c1-64)" = "$(sha256sum "$D/reference/flags.txt" | cut -c1-64)" ] \
    || stop "reference/flags.txt differs between the machines"
if [ "$STEP" = smoke ]; then arms="s1:8"; else
    arms=""
    for letter in $passed; do arms="$arms $letter:8 $letter:10"; done
    [ "${NO_MAIN:-0}" = 1 ] || arms="$arms m:8"
fi
for arm in $arms; do
    letter=${arm%%:*}
    if [ "$letter" = m ]; then
        files="train_t1_04 train_flair train_t1_04_res train_flair_res test_t1_04 test_flair test_t1_04_res test_flair_res train_zc test_zc"
        here=$(cd "$D/bank_causal_nofield_fixedpos" && for f in $files; do sha256sum "$f.npy"; done)
        there=$(remote "cd $R/bank_causal_nofield_fixedpos && for f in $files; do sha256sum \$f.npy; done" 2> /dev/null || true)
        if [ "$here" = "$there" ]; then
            echo "the main bank on CREATE is the PC's (ten files' checksums)"
        elif [ "${DRY:-0}" = 1 ]; then
            echo "NOTE: the main bank on CREATE lacks files or differs ($(wc -l <<< "$there") of 10 checksums read), so a real run would stop here: run create/copy_banks.sh m"
        else
            stop "the main bank's scans, residuals or latents differ between the PC and CREATE: run create/copy_banks.sh m"
        fi
        continue
    fi
    grep -qw "$letter" <<< "$passed" || stop "bank $letter has not passed its gates"
    if remote "test -s $R/bank_causal_nofield_fixedpos_s279$letter/READY279.json"; then continue; fi
    [ "${DRY:-0}" = 1 ] || stop "bank $letter is not on CREATE with its checksums confirmed: run create/copy_banks.sh $letter"
    echo "NOTE: bank $letter is not on CREATE yet, so a real run would stop here"
done
# listed first, then searched: under pipefail, grep -q ending a pipe early would hide a match
names_here=$(ls "$D/runs" "$D/logs")
names_there=$(remote "ls $R/runs $R/logs")
! grep -qE "$RUNS" <<< "$names_here" || stop "a stage 279 run or log of this step already exists on the PC"
! grep -qE "$RUNS" <<< "$names_there" || stop "a stage 279 run or log of this step already exists on CREATE"
queue=$(remote "squeue -u \$USER -h -o %j")
# The queued test job does not block the training jobs (20 Dec 21:05: CREATE's priority is nearly all waiting time, so
# they are queued behind it at once; if the test job fails they are cancelled before they start).
[ "$STEP" = train ] && queue=$(grep -vx 's279-smoke' <<< "$queue" || true)
! grep -q '^s279' <<< "$queue" || stop "a stage 279 job is already queued or running on CREATE"
echo "checks passed: trainer ${WARM_SHA:0:12}; arms:$(printf ' %s' $arms)"

run remote "mkdir -p $R/stage279"
here=$(sha256sum "$S/create/job.sbatch" | cut -c1-64)
there=$(remote "sha256sum $R/stage279/job.sbatch 2> /dev/null || true" | cut -c1-64)
if [ "$there" = "$here" ]; then
    echo "stage279/job.sbatch already matches (${here:0:12})"
else
    [ -z "$there" ] || stop "$R/stage279/job.sbatch exists and differs"
    run scp -q -o BatchMode=yes -o ControlPath="$CM" "$S/create/job.sbatch" "create:$R/stage279/job.sbatch"
    if [ "${DRY:-0}" != 1 ]; then
        [ "$(remote "sha256sum $R/stage279/job.sbatch" | cut -c1-64)" = "$here" ] || stop "checksum differs for job.sbatch"
        echo "copied stage279/job.sbatch (${here:0:12})"
    fi
fi
for arm in $arms; do
    letter=${arm%%:*} units=${arm##*:}
    if [ "$STEP" = smoke ]; then
        run remote "sbatch --job-name=s279-smoke --time=00:40:00 --cpus-per-task=4 --mem=32G \
            --export=ALL,LETTER=$letter,UNITS=$units,SEEDS=6,STEPS=200,EVERY=100,NAME_TAG=_smoke $R/stage279/job.sbatch"
    else
        run remote "sbatch --job-name=s279-$letter-$units --export=ALL,LETTER=$letter,UNITS=$units $R/stage279/job.sbatch"
    fi
done
[ "${DRY:-0}" = 1 ] && { echo "dry run: nothing was copied or submitted"; exit 0; }
echo "submitted. Next: bash $S/wait.sh"
