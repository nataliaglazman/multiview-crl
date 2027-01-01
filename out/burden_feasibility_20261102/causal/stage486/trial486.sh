#!/bin/bash
# Stage 486's own job script on made-up scans of 32 voxels (lab PC), beginning where stage 481's rehearsal ended. Few processes.   bash trial486.sh WORK   (WORK holds stage 481's rehearsal: checkout/, bin/)
set -uo pipefail
S=$(cd "$(dirname "$0")" && pwd); D=out/burden_feasibility_20261102 W=$1; M=$W/checkout; R=$M/$D O=$D/adni/stage486
[ -s "$R/adni/stage481/net.json" ] || { echo "stage 481's rehearsal is not there"; exit 1; }
rm -rf "${R:?}/stage486" "${R:?}/adni/stage486"; mkdir -p "$R/stage486"; cp "$S"/*.py "$S"/*.sh "$S"/RULES.md "$R/stage486/"
sed -i -e '/^for pair in/,/^done/d' -e 's# stage418u/frozen_u.sha256##' -e 's/--jobs [0-9]/--jobs 1/' "$R/stage486/job486.sh"
(cd "$R/stage486" && sha256sum RULES.md *.py *.sh > frozen.sha256); (cd "$R/stage481" && sha256sum RULES.md *.py *.sh > frozen.sha256)
export PATH=$W/bin:$PATH PYTHONDONTWRITEBYTECODE=1 PYTHONWARNINGS=ignore S409_TRAIN=72 S476_TRIAL=1 S476_STEP=200
cd "$M" || exit 1
mkdir -p $O/logs; touch $O/logs/score486_protocol.done   # the made-up people have no scanner table
bash $D/stage486/job486.sh | cut -c1-260
cut -c1-230 $O/answer.txt; cat $O/recount.txt
echo TRIAL DONE
