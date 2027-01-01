#!/bin/bash
# Stage 295 (rules in causal/stage295/NOTES.md): queues the same runs on CREATE as well (the user, 21 Dec 22:20:
# "Queue on CREATE"), because Run:ai's scheduler keeps stopping the A100 jobs there. Six jobs, one per bank and
# width, ten seeds each on one A100 (create/job.sbatch); the run names are Run:ai's. A seed already finished on
# Run:ai is not trained: stage295/done_elsewhere.txt on CREATE names those runs (written here, then kept current by
# the watcher).
#   bash out/burden_feasibility_20261102/causal/stage295/submit_create295.sh [LETTER...]     (default a10 a20 a40)
# Read-only checks first: the banks' gates passed; CREATE's trainer, wrapper and reference flags are the recipe's
# (the wrapper is also compared with Run:ai's); each bank is on CREATE with its checksums confirmed (READY295.json);
# no stage 295 run, log or job exists on CREATE. Then job.sbatch goes to CREATE's stage295/ (checksum checked).
# DRY=1 makes every check and prints the copy and the submissions in place of doing them.
set -euo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
S=$D/causal/stage295
PY=${PY:-$HOME/miniconda3/envs/monai_env/bin/python}
CM=/run/user/$(id -u)/cm-create
T=/scratch/users/k24058220/crl-2/multiview-crl
R=$T/$D
RA=/nfs/home/nglazman/crl-2/multiview-crl/$D
WARM_SHA=69506dc923872e8d2d40646a5eb041ed1a19ff5a1449106d24663c2f247743cd
RUNS='fixedpos_s295a(10|20|40)_abl_codebatch_predict1_c(8|10)_20k_a100_s([6-9]|1[0-5])(\.log)?$'
run() { if [ "${DRY:-0}" = 1 ]; then echo "+ $*"; else "$@"; fi; }
remote() { ssh -o BatchMode=yes -o ConnectTimeout=30 -o ControlPath="$CM" create "$@"; }
runai() { ssh -o BatchMode=yes -o ConnectTimeout=30 aicheadnode "$@"; }
stop() { echo "STOP: $1"; exit 1; }

passed=$("$PY" -I -c "import json; print(' '.join(k for k, v in json.load(open('$S/gates.json')).items() if v['passes']))")
letters=${*:-a10 a20 a40}
for letter in $letters; do grep -qw "$letter" <<< "$passed" || stop "bank $letter has not passed its gates"; done
echo "banks: $letters (gates passed: $passed)"
remote true || stop "CREATE cannot be reached through $CM (log in again: ssh create, and approve at the portal)"
there=$(remote "sha256sum $R/warm.py" | cut -c1-64)
[ "$there" = "$WARM_SHA" ] || stop "CREATE's tracked warm.py is not the recipe's (${there:0:12})"
remote "grep -q THREADS $R/runai_warm.sh" || stop "CREATE's runai_warm.sh is missing or takes no THREADS"
[ "$(remote "sha256sum $R/runai_warm.sh" | cut -c1-64)" = "$(runai "sha256sum $RA/runai_warm.sh" | cut -c1-64)" ] \
    || stop "runai_warm.sh differs between CREATE and Run:ai"
[ "$(remote "sha256sum $R/reference/flags.txt" | cut -c1-64)" = "$(sha256sum "$D/reference/flags.txt" | cut -c1-64)" ] \
    || stop "reference/flags.txt differs between the machines"
for letter in $letters; do
    remote "test -s $R/bank_causal_nofield_fixedpos_s295$letter/READY295.json" \
        || stop "bank $letter is not on CREATE with its checksums confirmed: run create/copy_banks.sh $letter"
done
# listed first, then searched: under pipefail, grep -q ending a pipe early would hide a match
names_there=$(remote "ls $R/runs $R/logs")
! grep -qE "$RUNS" <<< "$names_there" || stop "a stage 295 run or log already exists on CREATE"
queue=$(remote "squeue -u \$USER -h -o %j")
! grep -q '^s295' <<< "$queue" || stop "a stage 295 job is already queued or running on CREATE"
used=$(remote "getfattr -n ceph.dir.rbytes --only-values /scratch/users/k24058220 2> /dev/null" | awk '{printf "%d", $1 / 1e9}')
[ "${used:-999}" -lt 198 ] || stop "CREATE's scratch holds $used of 200 GB"
done_ra=$(runai "cd $RA/logs && for f in *fixedpos_s295a*_a100_s*.log; do [ \"\$(tail -c 300 \$f | tr -d '\\0' | tail -1)\" = DONE ] && echo \${f%.log}; done" | grep -E "$RUNS" || true)
echo "checks passed: trainer ${WARM_SHA:0:12}; scratch $used of 200 GB; finished on Run:ai and so not trained on CREATE: $(grep -c . <<< "$done_ra" || true) runs"

run remote "mkdir -p $R/stage295"
here=$(sha256sum "$S/create/job.sbatch" | cut -c1-64)
there=$(remote "sha256sum $R/stage295/job.sbatch 2> /dev/null || true" | cut -c1-64)
if [ "$there" = "$here" ]; then
    echo "stage295/job.sbatch already matches (${here:0:12})"
else
    [ -z "$there" ] || stop "$R/stage295/job.sbatch exists and differs"
    run scp -q -o BatchMode=yes -o ControlPath="$CM" "$S/create/job.sbatch" "create:$R/stage295/job.sbatch"
    if [ "${DRY:-0}" != 1 ]; then
        [ "$(remote "sha256sum $R/stage295/job.sbatch" | cut -c1-64)" = "$here" ] || stop "checksum differs for job.sbatch"
        echo "copied stage295/job.sbatch (${here:0:12})"
    fi
fi
if [ "${DRY:-0}" = 1 ]; then
    echo "+ write $R/stage295/done_elsewhere.txt:"; sed 's/.*fixedpos_/    /' <<< "$done_ra"
else
    remote "cat > $R/stage295/done_elsewhere.txt.part && mv $R/stage295/done_elsewhere.txt.part $R/stage295/done_elsewhere.txt" <<< "$done_ra"
    for letter in $letters; do for units in 8 10; do
        echo "would train, bank $letter at $units units: $(remote "cd $T && DRY=1 LETTER=$letter UNITS=$units bash $R/stage295/job.sbatch" | grep -c '^+ THREADS=3') seeds"
    done; done
fi
for letter in $letters; do for units in 8 10; do
    run remote "sbatch --job-name=s295-$letter-$units --export=ALL,LETTER=$letter,UNITS=$units $R/stage295/job.sbatch"
done; done
[ "${DRY:-0}" = 1 ] && { echo "dry run: nothing was copied or submitted"; exit 0; }
echo "submitted. The watcher (wait295b.sh) follows both clusters."
