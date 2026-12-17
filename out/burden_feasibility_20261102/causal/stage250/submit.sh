#!/bin/bash
# Stage 250 (rules in causal/stage250/NOTES.md, written before any of it): the frozen recipe at 8 units on 20,000
# training subjects, seeds 6-15. Run on the PC only with the user's OK for Run:ai.
#   bash causal/stage250/submit.sh bank     step 1: one CPU job renders the bank and runs gates G1-G4 (burden-s250-bank)
#   bash causal/stage250/submit.sh train    step 2: two A100 jobs of five seeds (burden-s250-a: 6-10, burden-s250-b:
#                                           11-15), once the bank's gates have passed
# Read-only checks come first: this stage's tests passed; runai can list jobs and none has these names; the run names
# are new on both machines; the cluster's generator, trainer and main bank are the ones the rules name. Then it copies
# the step's scripts into the cluster's untracked stage250/ folder (checksums checked; an existing copy must match) and
# submits. DRY=1 makes every check and prints the copies and submissions in place of doing them. RESUME=1 lets step 1
# continue a bank that an earlier job left unfinished.
set -euo pipefail
cd "$(dirname "$0")/../../../.."
STEP=${1:-}
case "$STEP" in bank | train) ;; *) echo "usage: submit.sh bank|train"; exit 1 ;; esac
D=out/burden_feasibility_20261102
S=$D/causal/stage250
HOST=${HOST:-aicheadnode}
REPO=/nfs/home/nglazman/crl-2/multiview-crl
R=$REPO/$D
MAIN=bank_causal_nofield_fixedpos
NEW=${MAIN}_n20k
RUNS='fixedpos_n20k_abl_codebatch_predict1_c8_20k_a100_s([6-9]|1[0-5])(\.log)?$'
WARM_SHA=69506dc923872e8d2d40646a5eb041ed1a19ff5a1449106d24663c2f247743cd
run() { if [ "${DRY:-0}" = 1 ]; then echo "+ $*"; else "$@"; fi; }
remote() { ssh -o BatchMode=yes "$HOST" "$@"; }
stop() { echo "STOP: $1"; exit 1; }

grep -q '^OK' "$S/tests.log" 2> /dev/null || stop "this stage's tests have not passed (tests.log)"
jobs=$(remote "runai training standard list --project nglazman --page-size 200 2>&1") \
    || stop "runai cannot list jobs (log in again on $HOST with runai login): $(tail -2 <<< "$jobs")"
! grep -qiE 'authentication failed|token has expired|runai login' <<< "$jobs" || stop "runai is not logged in on $HOST"
if [ "$STEP" = bank ]; then names="burden-s250-bank"; else names="burden-s250-a burden-s250-b"; fi
for name in $names; do ! grep -qw -- "$name" <<< "$jobs" || stop "a job named $name already exists"; done
# listed first, then searched: under pipefail, grep -q ending a pipe early would hide a match
names_here=$(ls "$D/runs" "$D/logs")
names_there=$(remote "ls $R/runs $R/logs")
! grep -qE "$RUNS" <<< "$names_here" || stop "a stage 250 run or log already exists on the PC"
! grep -qE "$RUNS" <<< "$names_there" || stop "a stage 250 run or log already exists on the cluster"

if [ "$STEP" = bank ]; then
    # The cluster's copies, read by diff on 17 Dec: bank.py and residual_bank.py lack two options this stage does not use.
    while read -r sha file; do
        there=$(remote "sha256sum $R/$file" | cut -c1-12)
        [ "$there" = "$sha" ] || stop "the cluster's $file is $there, not $sha"
    done <<< "36221d298b6e bank.py
3eeca822c328 residual_bank.py
$(sha256sum $D/residual.py | cut -c1-12) residual.py
$(sha256sum $D/reference/flags.txt | cut -c1-12) reference/flags.txt"
    here=$(cd "$D/$MAIN" && stat -c '%s %n' ./*.np[yz] | sort -k2)
    there=$(remote "cd $R/$MAIN && stat -c '%s %n' ./*.np[yz] | sort -k2")
    [ "$here" = "$there" ] || stop "the main bank's files differ in size between the machines"
    for f in train_zc train_vox val_zc test_zc test_vox; do
        [ "$(remote "sha256sum $R/$MAIN/$f.npy" | cut -c1-64)" = "$(sha256sum "$D/$MAIN/$f.npy" | cut -c1-64)" ] \
            || stop "the main bank's $f.npy differs between the machines"
    done
    if remote "test -e $R/$NEW"; then
        [ "${RESUME:-0}" = 1 ] || stop "$NEW already exists on the cluster (RESUME=1 continues it)"
    fi
    free=$(remote "df -BG --output=avail $R | tail -1" | tr -dc 0-9)
    [ "$free" -ge 200 ] || stop "only $free GB free on the cluster's disk"
    echo "main bank and generator as expected; $free GB free"
    files="grow_bank.py job_bank.sh"
else
    there=$(remote "sha256sum $R/warm.py" | cut -c1-64)
    [ "$there" = "$WARM_SHA" ] || stop "the cluster's tracked warm.py is not the recipe's (${there:0:12})"
    remote "grep -q THREADS $R/runai_warm.sh" || stop "the cluster's runai_warm.sh is missing or takes no THREADS"
    if remote "grep -q '\"train\": 20000' $R/$NEW/READY.json 2> /dev/null"; then
        echo "trainer as expected (${there:0:12}); the bank's gates have passed"
    elif [ "${DRY:-0}" = 1 ]; then
        echo "trainer as expected (${there:0:12}); NOTE: the bank is not built yet, so a real run would stop here"
    else
        stop "$NEW has no READY.json on the cluster: run step 1 and read its gates first"
    fi
    files="job.sh"
fi
echo "checks passed"

run remote "mkdir -p $R/stage250"
for f in $files; do
    here=$(sha256sum "$S/$f" | cut -c1-64)
    there=$(remote "sha256sum $R/stage250/$f 2> /dev/null || true" | cut -c1-64)
    if [ "$there" = "$here" ]; then echo "stage250/$f already matches (${here:0:12})"; continue; fi
    [ -z "$there" ] || stop "$R/stage250/$f exists and differs"
    run scp -q -o BatchMode=yes "$S/$f" "$HOST:$R/stage250/$f"
    if [ "${DRY:-0}" != 1 ]; then
        [ "$(remote "sha256sum $R/stage250/$f" | cut -c1-64)" = "$here" ] || stop "checksum differs for stage250/$f"
        echo "copied stage250/$f (${here:0:12})"
    fi
done
common="--project nglazman --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm"
common="$common --cpu-memory-request 64G --cpu-memory-limit 128G --host-path path=/nfs,mount=/nfs,readwrite"
if [ "$STEP" = bank ]; then
    cmd="cd $REPO && bash $D/stage250/job_bank.sh >> $D/logs/stage250_bank.log 2>&1"
    run remote "runai training standard submit burden-s250-bank $common --cpu-core-request 32 --cpu-core-limit 32 \
        --command -- bash -c \"$cmd\""
else
    for part in "a 6 7 8 9 10" "b 11 12 13 14 15"; do
        read -r tag seeds <<< "$part"
        cmd="cd $REPO && bash $D/stage250/job.sh $seeds > $D/logs/stage250_$tag.log 2>&1"
        run remote "runai training standard submit burden-s250-$tag $common --node-type A100 --gpu-devices-request 1 \
            --cpu-core-request 16 --cpu-core-limit 32 --command -- bash -c \"$cmd\""
    done
fi
[ "${DRY:-0}" = 1 ] && { echo "dry run: nothing was copied or submitted"; exit 0; }
echo "submitted: $names. Next: bash $S/wait.sh $STEP"
