#!/bin/bash
# Stage 481's own job scripts on made-up scans of 32 voxels (lab PC), beginning where stage 476's rehearsal ended.   bash trial481.sh WORK
set -uo pipefail
S=$(cd "$(dirname "$0")" && pwd); D=out/burden_feasibility_20261102 PY=/home/ng24/miniconda3/envs/monai_env/bin/python W=$1 OLD=/data/natalia/stage476_trial/checkout
[ ! -e "$W/checkout" ] || { echo "$W/checkout exists"; exit 1; }
mkdir -p "$W/bin"; cp -a "$OLD" "$W/checkout"; M=$W/checkout; R=$M/$D
find "$R/adni" -type l | while read -r l; do t=$(readlink "$l"); case "$t" in "$OLD"/*) ln -sfn "$M/${t#"$OLD"/}" "$l" ;; esac; done   # no link may lead back into the old rehearsal
mkdir -p "$R/stage481"; cp "$S"/*.py "$S"/*.sh "$S"/RULES.md "$R/stage481/"
sed -i -e '/^for pair in/,/^done/d' -e '/frozen_u.sha256/d' "$R/stage481/job_score481.sh"; sed -i -e '/^for pair in stage305/,/^done/d' "$R/stage481/job_train481.sh"
(cd "$R/stage481" && sha256sum RULES.md *.py *.sh > frozen.sha256); (cd "$R/stage476" && sha256sum RULES.md *.py *.sh > frozen.sha256)
printf '#!/bin/bash\nexec %s "$@"\n' "$PY" > "$W/bin/python"; chmod +x "$W/bin/python"; export PATH=$W/bin:$PATH
export PYTHONDONTWRITEBYTECODE=1 PYTHONWARNINGS=ignore S409_TRAIN=72 S409_PROCS=2 S476_TRIAL=1 S476_STEP=200
cd "$M" || exit 1
A=$D/adni O=$D/adni/stage481
export S415_STEPS=200 S415_EVERY=100 S415_SAVE=50 S415_REBUILD=100 S415_AT=200 S418_LOOK=100 S418_TASK_EVERY=100 S415_LIMIT=1500 S415_BOXES_SHA=$(sha256sum $A/stage212/parcels212.npz | cut -c1-12)
echo "refused before the strengths: $(bash $D/stage481/job_train481.sh 42 | tail -n 1 | cut -c21-)"
echo "refused before the training: $(bash $D/stage481/job_score481.sh net | tail -n 1 | cut -c21-)"
again() { rm -rf "$M/${O:?}"; bash $D/stage481/job_score481.sh step > "$W/$1.log" 2>&1; cut -c1-260 "$W/$1.log"; head -n 3 $O/pull.txt; head -n 3 $O/step.txt; }
S481_WANTED=.99 again stopped; echo "refused after STOP: $(bash $D/stage481/job_train481.sh 42 | tail -n 1 | cut -c21-)"
S481_WANTED=.30 again step
bash $D/stage481/job_train481.sh 42 > "$W/train.log" 2>&1; cut -c1-260 "$W/train.log"
grep -hE "^stage 4|^aim of|^second task|^parts of small" $A/logs/*aimalign481*.log | cut -c1-200
mkdir -p $O/logs; touch $O/logs/net_score481_protocol.done   # the made-up people have no scanner table
bash $D/stage481/job_score481.sh net > "$W/net.log" 2>&1; cut -c1-260 "$W/net.log"; head -5 $O/net.txt; cat $O/recount_net.txt
echo TRIAL DONE
