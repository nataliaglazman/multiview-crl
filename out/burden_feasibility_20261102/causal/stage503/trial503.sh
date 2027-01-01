#!/bin/bash
# Stage 503's own job on made-up scans of 32 voxels (lab PC), beginning where stage 481's rehearsal ended.   bash trial503.sh ready WORK | job WORK | stopped WORK
#   ready: a copy of that rehearsal, the detail's tables, attempt 24 by its own job script, stand-ins for the autoencoder and the people tables.
#   job: the job from start to end.   stopped: the same in a second copy, but the pod is taken away after the save at step 100 and starts again.
set -uo pipefail
S=$(cd "$(dirname "$0")" && pwd); D=out/burden_feasibility_20261102 PY=/home/ng24/miniconda3/envs/monai_env/bin/python W=$2 OLD=/data/natalia/stage481_trial/checkout
L9=/home/ng24/projects/multiview-crl/out/burden_feasibility_20261102/causal/stage418/l9
export PYTHONDONTWRITEBYTECODE=1 PYTHONWARNINGS=ignore S409_TRAIN=72 S409_PROCS=2 S476_TRIAL=1 S476_STEP=200 S503_EARLY=100 S420_EDGE=32 S418_PATTERNS=32
export S415_STEPS=200 S415_EVERY=100 S415_SAVE=50 S415_REBUILD=100 S418_LOOK=100 S418_TASK_EVERY=100 S415_LIMIT=1500
relink() { find "$2/$D/adni" -type l | while read -r l; do t=$(readlink "$l"); case "$t" in "$1"/*) ln -sfn "$2/${t#"$1"/}" "$l" ;; esac; done; }   # no link may lead back into the old copy
programs() { # CHECKOUT: this stage's programs, without the checks of files that the rehearsal does not have as they are on the cluster
    local R=$1/$D; rm -rf "${R:?}/stage503"; mkdir -p "$R/stage503"; cp "$S"/*.py "$S"/*.sh "$S"/RULES.md "$R/stage503/"
    sed -i -e '/^for pair in/,/^done/d' -e 's# stage418u/frozen_u.sha256##' -e 's/--jobs [0-9]/--jobs 2/' "$R/stage503/job503.sh"; sed -i '/^for pair in stage305/,/^done/d' "$R/stage503/train503.sh"
    (cd "$R/stage503" && sha256sum RULES.md *.py *.sh > frozen.sha256)
    cp "$L9"/../../stage481/{score481,recount481,recount478}.py "$R/stage481/"; (cd "$R/stage481" && sha256sum RULES.md *.py *.sh > frozen.sha256)   # the old rehearsal ended before their last change
}
M=$W/checkout; R=$M/$D A=$D/adni
export PATH=$W/bin:$PATH
case "$1" in
ready)
    if [ ! -e "$W/copied" ]; then   # a second call goes on where the first one was stopped
    [ ! -e "$M" ] || { echo "$M exists"; exit 1; }
    mkdir -p "$W/bin"; printf '#!/bin/bash\nexec %s "$@"\n' "$PY" > "$W/bin/python"; chmod +x "$W/bin/python"
    cp -a "$OLD" "$M"; relink "$OLD" "$M"
    mkdir -p "$R/stage418p9"; cp "$L9"/{aim418,fly418,local415,runl418,targets418,warm}.py "$L9"/{RULES_L9.md,job_train418p9.sh} "$R/stage418p9/"
    sed -i '/^for pair in stage305/,/^done/d' "$R/stage418p9/job_train418p9.sh"; (cd "$R/stage418p9" && sha256sum * > frozen_p9.sha256)
    rm -f "$R/adni/stage418p/targets_local.npz"; touch "$W/copied"
    fi
    programs "$M"; cd "$M" || exit 1
    export S415_BOXES_SHA=$(sha256sum $A/stage212/parcels212.npz | cut -c1-12)
    [ -s $A/stage418p/targets_local.npz.sha256 ] || PYTHONPATH=$D/stage418p9:$(printf "$D/stage%s:" 418u 409b 406 400 384 376 371 375 344 339 328 331 323 318 317 305 304/quick 281 260 251 187 208 90 355 345 343 340 330 410)$D:out/regional_pilot_20261028/shim:. OMP_NUM_THREADS=4 python $D/stage418p9/targets418.py local --adni $A --out $A/stage418p/targets_local.npz 2>&1 | tail -n 2 | cut -c1-300
    (cd $A/stage418p && sha256sum targets_local.npz > targets_local.npz.sha256)
    S415_AT="100 200" bash $D/stage418p9/job_train418p9.sh 11 42 2>&1 | tail -n 3 | cut -c1-250
    python - "$A" <<'EOT'
import shutil, sys
from pathlib import Path
import numpy as np
a, n, q = Path(sys.argv[1]), "adni_n4_96_codebatch_predict0_c512_20k_j1p5_aeenc_scanonly_s42", "adni_n4_96_codebatch_predict0_c512_20k_j1p5_aerecon_scanonly_s42"
shutil.copytree(a / "runs" / n, a / "runs" / q, dirs_exist_ok=True)   # the usual network stands in for the autoencoder
(a / "stage344/exports").mkdir(parents=True, exist_ok=True)
shutil.copy(a / f"stage333/exports/{n}_step00200.npz", a / f"stage344/exports/{q}_step00200.npz")
d = dict(np.load(a / "stage418u/local/people.npz"))
for table, more in (("stage384", 0), ("stage400", 12)):
    (a / table / "local").mkdir(parents=True, exist_ok=True)
    np.savez(a / table / "local/people.npz", **(d | {"y": np.hstack([d["y"], np.random.default_rng(1).normal(size=(len(d["y"]), more))])}))
EOT
    echo READY ;;
job | stopped)
    [ -e "$R/adni/stage344/exports" ] || { echo "not ready"; exit 1; }
    if [ "$1" = stopped ]; then [ ! -e "$W/again" ] || { echo "$W/again exists"; exit 1; }; cp -a "$M" "$W/again"; relink "$M" "$W/again"; M=$W/again; R=$M/$D; fi
    [ -n "${KEEP:-}" ] || rm -rf "${R:?}/adni/stage503" "${R:?}"/adni/runs/*aimblend503* "${R:?}"/adni/logs/*aimblend503* "${R:?}"/adni/preempted/*aimblend503*
    programs "$M"; cd "$M" || exit 1
    export S415_AT=200 S415_BOXES_SHA=$(sha256sum $A/stage212/parcels212.npz | cut -c1-12)
    LOG=$A/logs/adni_n4_96_codebatch_predict0_aimblend503_c512_20k_j1p5_aeenc_scanonly_s42.log
    if [ "$1" = stopped ]; then
        setsid bash $D/stage503/job503.sh > "$W/$1.log" 2>&1 & pod=$!
        for ((i = 0; i < 600; i++)); do [ -e $A/runs/*aimblend503*_s42/model_00100.pt ] && grep -qa "^step  *1[05]0 " $LOG && break; sleep .1; done
        sleep .5; pkill -KILL -s $pod; wait $pod 2> /dev/null; pgrep -s $pod > /dev/null && echo "something of the pod still runs"; echo "the pod was taken away after: $(grep -a '^step ' $LOG | tail -n 1 | cut -c1-60)"
    fi
    bash $D/stage503/job503.sh >> "$W/$1.log" 2>&1; cut -c1-230 "$W/$1.log"
    grep -hE "^stage 503|^aim of|^second task|^parts of small|stopped after" $LOG | cut -c1-190
    [ "$1" = job ] && { echo; cut -c1-230 $A/stage503/answer.txt; echo; cut -c1-300 $A/stage503/recount.txt; echo "again, all done: $(bash $D/stage503/job503.sh | tail -n 2 | cut -c21-120 | tr '\n' ';')"; } ;;
esac
echo TRIAL DONE "$1"
