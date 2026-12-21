#!/bin/bash
# Stage 285's submission to CREATE (rules in causal/stage285/NOTES.md). Copies the job script there, then checks: the
# lasting connection; the files the job uses have the same sha256 on CREATE as on the PC (stage 275's trainer and
# parcels, stage 145's crop_warm.py, this job script); no run or log of these names there (listed into a variable).
#   DRY=1 bash causal/stage285/create/submit.sh     copy and checks only
#   bash causal/stage285/create/submit.sh           the five 40,000-step jobs, then starts wait.sh on the PC
set -uo pipefail
cd "$(dirname "$0")/../../.."   # out/burden_feasibility_20261102
S=causal/stage285
CM=/run/user/$(id -u)/cm-create
T=/scratch/users/k24058220/crl-2/multiview-crl/out/burden_feasibility_20261102
P=ssl_geo16pb_untied_nores_nb1999_t104_causal_nofield_fixedpos_codebatch_c8x16_40k_a100
dst() { ssh -o BatchMode=yes -o ConnectTimeout=30 -o ControlPath="$CM" create "$1" 2> /dev/null; }
dst true || { echo "FAILED: no connection to CREATE (open one with the portal approval first)"; exit 1; }
dst "mkdir -p $T/stage285 && cat > $T/stage285/job.sbatch" < $S/create/job.sbatch || { echo "FAILED: copy"; exit 1; }
here=$(for f in causal/stage145/crop_warm.py causal/stage275/parcel_warm.py causal/stage151/parcels.npz \
       $S/create/job.sbatch; do sha256sum < $f; done)
there=$(dst "cd $T && for f in stage145/crop_warm.py stage275/parcel_warm.py stage275/geo_parcels151.npz stage285/job.sbatch; do sha256sum < \$f; done")
[ -n "$there" ] && [ "$here" = "$there" ] || { echo "FAILED: the files on CREATE differ from the PC's"; exit 1; }
echo "files on CREATE equal the PC's"
existing=$(dst "cd $T && ls runs logs 2> /dev/null")
if grep -q "${P}_s" <<< "$existing"; then echo "FAILED: runs or logs named ${P}_s* exist on CREATE"; exit 1; fi
echo "no runs or logs of these names on CREATE"
if [ "${DRY:-0}" = 1 ]; then echo "DRY: nothing submitted"; exit 0; fi
job=$(dst "cd $T && sbatch --parsable stage285/job.sbatch")
[ -n "$job" ] || { echo "FAILED: sbatch"; exit 1; }
echo "$(date '+%F %T') job array $job submitted (seeds 166-170)"
cd ../..
nohup bash out/burden_feasibility_20261102/$S/wait.sh "$job" > out/burden_feasibility_20261102/$S/logs/wait.log 2>&1 &
echo "wait.sh started"
