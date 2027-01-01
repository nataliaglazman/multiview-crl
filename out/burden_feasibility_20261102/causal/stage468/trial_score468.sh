#!/bin/bash
# The scoring job itself on made-up people, three worlds.   bash trial_score468.sh   (needs /data/natalia/stage468_trial/score/checkout, a copy of stage 447's made-up checkout)
set -u
S=$(cd "$(dirname "$0")" && pwd); cd /data/natalia/stage468_trial/score/checkout || exit 1
D=out/burden_feasibility_20261102; H=$D/stage468 A=$D/adni; export PATH=$PWD/../bin:$PATH S468_COUNT=300,80,5 JOBS=6
mkdir -p ../bin; ln -sfn /home/ng24/miniconda3/envs/monai_env/bin/python ../bin/python
[ -e $D/reference ] || ln -s "$(realpath "$S/../../reference")" $D/reference
for w in ${WORLDS:-good flat hides}; do
    rm -rf $H $A/stage468; mkdir -p $H; cp "$S"/{NOTES.md,score468.py,job_score468.sh,world468.py} $H/
    sed -i 's/^check .*$/true/' $H/job_score468.sh
    PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$D/stage384:$D/stage376:$D/stage371:$D/stage375:$D/stage304/quick:$D/stage281:$D/stage187:$D/stage251:$D/stage90:$D/stage305:$D/stage317:$D/stage318:$D/stage323:$D/stage260:$D/stage208:$D/stage328:$D:out/regional_pilot_20261028/shim:. python $H/world468.py $w || exit 1
    t=$SECONDS; bash $H/job_score468.sh | cut -c1-400; echo "$((SECONDS - t)) s"
    python "$S/recount468.py" $A/stage468/score/draws.npz $A/stage468/score/result.json; sed -n '1,/^$/p' $A/stage468/score/rule.txt; cp $A/stage468/score/rule.txt ../rule_$w.txt
done
