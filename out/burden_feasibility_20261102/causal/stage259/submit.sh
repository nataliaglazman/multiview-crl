#!/bin/bash
# Stage 259 (rules in causal/stage259/NOTES.md, written before any of it): stage 250's ten 8-unit codes trained on, on
# the 20,000 subjects, to 200,000 steps in nine blocks. Run on the PC only with the user's OK for Run:ai.
#   bash causal/stage259/submit.sh      two A100 jobs of five seeds (burden-s259-a: 6-10, burden-s259-b: 11-15)
# Read-only checks come first: this stage's tests passed; the trainer copy is the tracked trainer plus the stored
# difference; runai can list jobs and none has these names; the block names are new on both machines; the cluster's
# trainer, wrapper, bank and stage 250's ten models are the ones the rules name (the models' checksums equal the PC's
# copies, which stage 250 scored). Then it copies job.sh and warm.py into the cluster's untracked stage259/ folder
# (checksums checked; an existing copy must match), links stage259/reference to the recipe's reference folder (the
# trainer reads its flags beside itself; stage 77 did the same) and submits. DRY=1 makes every check and prints the
# copies and submissions in place of doing them.
set -euo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
S=$D/causal/stage259
HOST=${HOST:-aicheadnode}
REPO=/nfs/home/nglazman/crl-2/multiview-crl
R=$REPO/$D
BANK=bank_causal_nofield_fixedpos_n20k
P=ssl_uni_jitter_nopatch_restail_t104_causal_nofield_fixedpos_n20k_abl_codebatch_predict1_c8_20k_a100
BLOCKS='fixedpos_n20k_abl_codebatch_predict1_c8_20k_a100_to[0-9]+k_s([6-9]|1[0-5])(_standin)?(\.log)?$'
WARM_SHA=69506dc923872e8d2d40646a5eb041ed1a19ff5a1449106d24663c2f247743cd
SEEDS="6 7 8 9 10 11 12 13 14 15"
run() { if [ "${DRY:-0}" = 1 ]; then echo "+ $*"; else "$@"; fi; }
remote() { ssh -o BatchMode=yes "$HOST" "$@"; }
stop() { echo "STOP: $1"; exit 1; }

grep -q '^OK' "$S/tests.log" 2> /dev/null || stop "this stage's tests have not passed (tests.log)"
[ "$(sha256sum "$S/warm_tracked.py" | cut -c1-64)" = "$WARM_SHA" ] || stop "warm_tracked.py is not the tracked trainer"
# diff ends with 1 when the files differ, which they must; only the comparison's result counts
{ diff -u "$S/warm_tracked.py" "$S/warm.py" || true; } | tail -n +3 | cmp -s - <(tail -n +3 "$S/warm.diff") \
    || stop "warm.py is not warm_tracked.py plus warm.diff"
! grep -q '^-[^-]' "$S/warm.diff" || stop "warm.diff removes lines of the tracked trainer"
jobs=$(remote "runai training standard list --project nglazman --page-size 200 2>&1") \
    || stop "runai cannot list jobs (log in again on $HOST with runai login): $(tail -2 <<< "$jobs")"
! grep -qiE 'authentication failed|token has expired|runai login' <<< "$jobs" || stop "runai is not logged in on $HOST"
names="burden-s259-a burden-s259-b"
for name in $names; do ! grep -qw -- "$name" <<< "$jobs" || stop "a job named $name already exists"; done
# listed first, then searched: under pipefail, grep -q ending a pipe early would hide a match
names_here=$(ls "$D/runs" "$D/logs")
names_there=$(remote "ls $R/runs $R/logs")
! grep -qE "$BLOCKS" <<< "$names_here" || stop "a stage 259 block or log already exists on the PC"
! grep -qE "$BLOCKS" <<< "$names_there" || stop "a stage 259 block or log already exists on the cluster"
! grep -qE '^stage259_[ab]\.log$' <<< "$names_there" || stop "a stage 259 job log already exists on the cluster"

there=$(remote "sha256sum $R/warm.py" | cut -c1-64)
[ "$there" = "$WARM_SHA" ] || stop "the cluster's tracked warm.py is not the recipe's (${there:0:12})"
remote "grep -q THREADS $R/runai_warm.sh && grep -q 'WARM=' $R/runai_warm.sh" \
    || stop "the cluster's runai_warm.sh is missing, or takes no THREADS or WARM"
[ "$(remote "sha256sum $R/reference/flags.txt" | cut -c1-64)" = "$(sha256sum "$D/reference/flags.txt" | cut -c1-64)" ] \
    || stop "reference/flags.txt differs between the machines"
remote "grep -q '\"train\": 20000' $R/$BANK/READY.json" || stop "$BANK has no READY.json on the cluster"
here=$(cd "$D/runs" && for s in $SEEDS; do sha256sum "${P}_s$s/model.pt"; done)
there=$(remote "cd $R/runs && for s in $SEEDS; do sha256sum ${P}_s\$s/model.pt; done")
[ "$here" = "$there" ] || stop "stage 250's models differ between the machines, or one is missing"
done_n=$(remote "cd $R/logs && for s in $SEEDS; do grep -cax DONE ${P}_s\$s.log; done" | grep -cx 1 || true)
[ "$done_n" = 10 ] || stop "only $done_n of stage 250's ten logs on the cluster end in DONE"
free=$(remote "df -BG --output=avail $R | tail -1" | tr -dc 0-9)
[ "$free" -ge 20 ] || stop "only $free GB free on the cluster's disk"
echo "checks passed: trainer ${WARM_SHA:0:12} plus $(grep -c '^+[^+]' "$S/warm.diff") added lines; stage 250's ten models" \
    "match; $free GB free"

run remote "mkdir -p $R/stage259"
for f in job.sh warm.py; do
    here=$(sha256sum "$S/$f" | cut -c1-64)
    there=$(remote "sha256sum $R/stage259/$f 2> /dev/null || true" | cut -c1-64)
    if [ "$there" = "$here" ]; then echo "stage259/$f already matches (${here:0:12})"; continue; fi
    [ -z "$there" ] || stop "$R/stage259/$f exists and differs"
    run scp -q -o BatchMode=yes "$S/$f" "$HOST:$R/stage259/$f"
    if [ "${DRY:-0}" != 1 ]; then
        [ "$(remote "sha256sum $R/stage259/$f" | cut -c1-64)" = "$here" ] || stop "checksum differs for stage259/$f"
        echo "copied stage259/$f (${here:0:12})"
    fi
done
run remote "cd $R/stage259 && { [ -L reference ] || ln -s ../reference reference; } && cmp reference/flags.txt ../reference/flags.txt"
common="--project nglazman --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm"
common="$common --cpu-memory-request 64G --cpu-memory-limit 128G --host-path path=/nfs,mount=/nfs,readwrite"
for part in "a 6 7 8 9 10" "b 11 12 13 14 15"; do
    read -r tag seeds <<< "$part"
    # appended, not overwritten: a pod that Run:ai starts again adds its own dated first line
    cmd="cd $REPO && bash $D/stage259/job.sh $seeds >> $D/logs/stage259_$tag.log 2>&1"
    run remote "runai training standard submit burden-s259-$tag $common --node-type A100 --gpu-devices-request 1 \
        --cpu-core-request 16 --cpu-core-limit 32 --command -- bash -c \"$cmd\""
done
[ "${DRY:-0}" = 1 ] && { echo "dry run: nothing was copied or submitted"; exit 0; }
echo "submitted: $names. Next: bash $S/wait.sh"
