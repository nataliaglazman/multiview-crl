#!/bin/bash
# Stage 295 (rules in causal/stage295/NOTES.md): submits the training to Run:ai's A100 nodes. Run only with the user's
# OK (given 21 Dec: "Build and submit", answering "Build the three banks and submit stage 295's 60 runs to Run:ai's
# A100s?"). Twelve jobs of five seeds on one A100 each: every bank whose gates passed (a10, a20, a40) at 8 and at 10
# units, seeds 6-10 (tag a) and 11-15 (tag b): burden-s295-a10-8-a, ...
#   bash causal/stage295/submit295.sh [LETTER...]        (default: every bank whose gates passed)
# Read-only checks come first: the banks' gates passed on the PC; runai can list jobs and none has these names; the
# cluster's trainer, wrapper and reference flags are the recipe's; each bank is on the cluster with its checksums
# confirmed (runai/copy_banks.sh writes READY295.json); the run names are new on both machines. Then it copies
# runai/job.sh into the cluster's untracked stage295/ folder (checksum checked; an existing copy must match) and
# submits. DRY=1 makes every check and prints the copy and the submissions in place of doing them.
set -euo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
S=$D/causal/stage295
PY=${PY:-$HOME/miniconda3/envs/monai_env/bin/python}
HOST=${HOST:-aicheadnode}
REPO=/nfs/home/nglazman/crl-2/multiview-crl
R=$REPO/$D
WARM_SHA=69506dc923872e8d2d40646a5eb041ed1a19ff5a1449106d24663c2f247743cd
run() { if [ "${DRY:-0}" = 1 ]; then echo "+ $*"; else "$@"; fi; }
remote() { ssh -o BatchMode=yes -o ConnectTimeout=30 "$HOST" "$@"; }
stop() { echo "STOP: $1"; exit 1; }

[ -s "$S/gates.json" ] || stop "no gates.json: the banks' gates have not been read (gates295.py)"
passed=$("$PY" -I -c "import json; print(' '.join(k for k, v in json.load(open('$S/gates.json')).items() if v['passes']))")
[ -n "$passed" ] || stop "no bank passed its gates"
letters=("$@"); [ ${#letters[@]} -gt 0 ] || read -r -a letters <<< "$passed"
for letter in "${letters[@]}"; do grep -qw "$letter" <<< "$passed" || stop "bank $letter has not passed its gates"; done
echo "banks: ${letters[*]} (gates passed: $passed)"
jobs=$(remote "runai training standard list --project nglazman --page-size 300 2>&1") \
    || stop "runai cannot list jobs (log in again on $HOST with runai login): $(tail -2 <<< "$jobs")"
! grep -qiE 'authentication failed|token has expired|runai login' <<< "$jobs" || stop "runai is not logged in on $HOST"
there=$(remote "sha256sum $R/warm.py" | cut -c1-64)
[ "$there" = "$WARM_SHA" ] || stop "the cluster's tracked warm.py is not the recipe's (${there:0:12})"
remote "grep -q THREADS $R/runai_warm.sh" || stop "the cluster's runai_warm.sh is missing or takes no THREADS"
[ "$(remote "sha256sum $R/reference/flags.txt" | cut -c1-64)" = "$(sha256sum "$D/reference/flags.txt" | cut -c1-64)" ] \
    || stop "reference/flags.txt differs between the machines"
# listed first, then searched: under pipefail, grep -q ending a pipe early would hide a match
names_here=$(ls "$D/runs" "$D/logs")
names_there=$(remote "ls $R/runs $R/logs")
names=()
for letter in "${letters[@]}"; do
    remote "test -s $R/bank_causal_nofield_fixedpos_s295$letter/READY295.json" \
        || stop "bank $letter is not on the cluster with its checksums confirmed: run runai/copy_banks.sh $letter"
    runs="fixedpos_s295${letter}_abl_codebatch_predict1_c(8|10)_20k_a100_s([6-9]|1[0-5])(\.log)?\$"
    ! grep -qE "$runs" <<< "$names_here" || stop "a stage 295 run or log of bank $letter already exists on the PC"
    ! grep -qE "$runs" <<< "$names_there" || stop "a stage 295 run or log of bank $letter already exists on the cluster"
    for units in 8 10; do for tag in a b; do names+=("burden-s295-$letter-$units-$tag"); done; done
done
for name in "${names[@]}"; do ! grep -qw -- "$name" <<< "$jobs" || stop "a job named $name already exists"; done
echo "checks passed: trainer ${WARM_SHA:0:12}; ${#names[@]} jobs to submit"

run remote "mkdir -p $R/stage295"
here=$(sha256sum "$S/runai/job.sh" | cut -c1-64)
there=$(remote "sha256sum $R/stage295/job.sh 2> /dev/null || true" | cut -c1-64)
if [ "$there" = "$here" ]; then
    echo "stage295/job.sh already matches (${here:0:12})"
else
    [ -z "$there" ] || stop "$R/stage295/job.sh exists and differs"
    run scp -q -o BatchMode=yes "$S/runai/job.sh" "$HOST:$R/stage295/job.sh"
    if [ "${DRY:-0}" != 1 ]; then
        [ "$(remote "sha256sum $R/stage295/job.sh" | cut -c1-64)" = "$here" ] || stop "checksum differs for stage295/job.sh"
        echo "copied stage295/job.sh (${here:0:12})"
    fi
fi
common="--project nglazman --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm"
common="$common --node-type A100 --gpu-devices-request 1 --cpu-core-request 16 --cpu-core-limit 32"
common="$common --cpu-memory-request 64G --cpu-memory-limit 128G --host-path path=/nfs,mount=/nfs,readwrite"
for letter in "${letters[@]}"; do
    for units in 8 10; do
        for part in "a 6 7 8 9 10" "b 11 12 13 14 15"; do
            read -r tag seeds <<< "$part"
            # the job's own log is appended to, so every start the scheduler makes leaves its START line
            cmd="cd $REPO && bash $D/stage295/job.sh $letter $units $seeds >> $D/logs/stage295_${letter}_${units}_$tag.log 2>&1"
            run remote "runai training standard submit burden-s295-$letter-$units-$tag $common --command -- bash -c \"$cmd\""
        done
    done
done
[ "${DRY:-0}" = 1 ] && { echo "dry run: nothing was copied or submitted"; exit 0; }
echo "submitted: ${names[*]}"
