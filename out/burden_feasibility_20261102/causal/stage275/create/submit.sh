#!/bin/bash
# Stage 275's submission to CREATE (rules in causal/stage275/NOTES.md). Checks first: the lasting connection; the
# copied files' sha256 on CREATE equal the PC's; no run or log of these names there (listed into a variable first).
#   DRY=1 bash causal/stage275/create/submit.sh     checks only
#   TEST=1 bash causal/stage275/create/submit.sh    a 200-step job at seed 166 (names with _test), waits for it and
#                                                   prints its step-0 record beside the PC smoke's
#   bash causal/stage275/create/submit.sh           the five 40,000-step jobs, then starts wait.sh on the PC
set -uo pipefail
cd "$(dirname "$0")/../../.."   # out/burden_feasibility_20261102
S=causal/stage275
CM=/run/user/$(id -u)/cm-create
T=/scratch/users/k24058220/crl-2/multiview-crl/out/burden_feasibility_20261102
P=ssl_geo16pb_untied_nores_t104_causal_nofield_fixedpos_codebatch_c8x16_40k_a100
dst() { ssh -o BatchMode=yes -o ConnectTimeout=30 -o ControlPath="$CM" create "$1" 2> /dev/null; }
dst true || { echo "FAILED: no connection to CREATE (open one with the portal approval first)"; exit 1; }
here=$(cd /tmp && { sha256sum < "$OLDPWD/causal/stage145/crop_warm.py"; sha256sum < "$OLDPWD/$S/parcel_warm.py";
       sha256sum < "$OLDPWD/$S/create/job.sbatch"; sha256sum < "$OLDPWD/causal/stage151/parcels.npz"; })
there=$(dst "cd $T && for f in stage145/crop_warm.py stage275/parcel_warm.py stage275/job.sbatch stage275/geo_parcels151.npz; do sha256sum < \$f; done")
[ -n "$there" ] && [ "$here" = "$there" ] || { echo "FAILED: the files on CREATE differ from the PC's (run copy.sh)"; exit 1; }
echo "files on CREATE equal the PC's"
TAG=""; [ "${TEST:-0}" = 1 ] && TAG=_test
existing=$(dst "cd $T && ls runs logs 2> /dev/null")
if grep -q "${P}${TAG}_s" <<< "$existing"; then echo "FAILED: runs or logs named ${P}${TAG}_s* exist on CREATE"; exit 1; fi
echo "no runs or logs of these names on CREATE"
if [ "${DRY:-0}" = 1 ]; then echo "DRY: nothing submitted"; exit 0; fi
if [ "${TEST:-0}" = 1 ]; then
    job=$(dst "cd $T && sbatch --parsable --array=166 --time=01:00:00 --export=ALL,STEPS=200,NAME_TAG=_test stage275/job.sbatch")
    [ -n "$job" ] || { echo "FAILED: sbatch"; exit 1; }
    echo "$(date '+%F %T') test job $job submitted"
    for _ in $(seq 1 120); do
        [ "$(dst "squeue -h -j $job | wc -l")" = 0 ] && break
        sleep 30
    done
    dst "cat $T/logs/stage275_166_$job.out; tail -1 $T/logs/${P}_test_s166.log"
    echo "CREATE step 0: $(dst "grep -a '^step     0 best' $T/logs/${P}_test_s166.log" | cut -c1-200)"
    echo "PC     step 0: $(grep -a '^step     0 best' $S/smoke/nores_s166.log | cut -c1-200)"
    exit 0
fi
job=$(dst "cd $T && sbatch --parsable stage275/job.sbatch")
[ -n "$job" ] || { echo "FAILED: sbatch"; exit 1; }
echo "$(date '+%F %T') job array $job submitted (seeds 166-170)"
cd ../..
nohup bash out/burden_feasibility_20261102/$S/wait.sh "$job" > out/burden_feasibility_20261102/$S/logs/wait.log 2>&1 &
echo "wait.sh started"
