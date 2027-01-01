#!/bin/bash
# Stage 493, part 2: the scoring itself (score493b.sh) on made-up people: stage 487's made-up networks, part 1's made-up set D, and the 1 mm copy that trial493t.sh trained.
#   bash trial493b.sh WORLD [one|three]        WORLD: after "trial493t.sh WORLD kill". three: the same copy also stands in for copies 1 and 2
set -uo pipefail
S=$(cd "$(dirname "$0")" && pwd); D=out/burden_feasibility_20261102 PY=/home/ng24/miniconda3/envs/monai_env/bin/python W=$1 HOW=${2:-one}
M=$W/checkout; R=$M/$D; A=$R/adni; N=adni_n4_192_codebatch_predict0_aimalign493_c512_20k_j3_aeenc5_scanonly_s
[ -s "$A/stage493/net/exports/${N}42_step1200.npz" ] || { echo "no made-up 1 mm copy"; exit 1; }
rm -rf "$A/stage493/net/score"; cp "$S"/{net493.py,recount493b.py,score493b.sh,test493b.py,runtest493b.sh,RULES2.md,run493.py,job_train493.sh} "$R/stage493/"
sums() { (cd "$R/stage493" && sha256sum "${@:2}" > "$1"); }
sums frozen2.sha256 run493.py job_train493.sh RULES2.md; sums frozen3.sha256 net493.py recount493b.py score493b.sh
(cd "$R/stage487" && [ -s frozen.sha256 ] || sha256sum *.py > frozen.sha256)
export PATH=$W/bin:$PATH S409_TRAIN=72 S409_PROCS=2 S476_TRIAL=1 S476_STEP=1200 S493_OLD_STEP=200 S481_WANTED=.30 PYTHONDONTWRITEBYTECODE=1
copies=42
if [ $HOW = three ]; then
    copies="42 1 2"
    for s in 1 2; do
        mkdir -p "$A/runs/$N$s"; cp "$A/runs/${N}42/"{model_01200.pt,report.json} "$A/runs/$N$s/"
        cp "$A/stage493/net/exports/${N}42_step1200.npz" "$A/stage493/net/exports/$N${s}_step1200.npz"; cp "$A/stage493/net/DONE_s42" "$A/stage493/net/DONE_s$s"
        sed 's/"seed": 42/"seed": '$s'/' "$A/stage493/net/curves/s42.json" > "$A/stage493/net/curves/s$s.json"
        cp "$A/stage276/exports/adni_n4_192_codebatch_predict0_c512_20k_j3_aeenc5_scanonly_s42_step20k.npz" "$A/stage276/exports/adni_n4_192_codebatch_predict0_c512_20k_j3_aeenc5_scanonly_s${s}_step20k.npz"
    done
fi
sed -i -e 's# stage418u/frozen_u.sha256##' -e '/^for pair in/,/^done/d' -e 's/--jobs 8/--jobs 3/; s/--jobs 5/--jobs 3/; s/--jobs 3 \&\& piece/--jobs 2 \&\& piece/' "$R/stage493/score493b.sh"
sums frozen3.sha256 net493.py recount493b.py score493b.sh
mkdir -p "$A/stage493/net/score"
for s in $copies; do mkdir -p "$A/stage493/net/score/s$s/logs"; touch "$A/stage493/net/score/s$s/scanner.json"; rm "$A/stage493/net/score/s$s/scanner.json"; done
mkdir -p "$A/stage493/net/score/logs"; for s in $copies; do touch "$A/stage493/net/score/logs/net493_protocol_s$s.done"; done   # the made-up people have no scanner table
bash "$R/stage493/score493b.sh" $copies 2>&1 | cut -c1-300
echo; cut -c1-300 "$A/stage493/net/score/answer.txt"; echo; cat "$A/stage493/net/score/recount.txt"
echo TRIAL DONE
