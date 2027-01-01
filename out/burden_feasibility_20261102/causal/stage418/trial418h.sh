#!/bin/bash
# Stage 418, attempt E on the made-up worlds: the job itself on stage 409's world with the draws of the other world put beside it.   bash trial418h.sh WORLD409 N_TRAIN
set -uo pipefail
S=$(cd "$(dirname "$0")" && pwd) W=${1:?} D=out/burden_feasibility_20261102; cd "$W" || exit 1
export PATH=/home/ng24/miniconda3/envs/monai_env/bin:$PATH S409_TRAIN=$2 S409_PROCS=4 S418_THREADS=4
mkdir -p "$D/stage418h"; cp "$S"/{RULES_H.md,inputs418.py,levels418.py,look418.py,predict418.py,job418h.sh} "$D/stage418h/"
sed -i -e "s/banks.sha256:[0-9a-f]*/banks.sha256:$(sha256sum "$D/stage364/banks.sha256" | cut -c1-12)/" -e "s/place.json:da16d7601f53/place.json:$(sha256sum "$D/adni/stage340/place.json" | cut -c1-12)/" "$D/stage418h/job418h.sh"
(cd "$D/stage418h" && sha256sum RULES_H.md inputs418.py levels418.py look418.py predict418.py job418h.sh > frozen_h.sha256)
bash "$D/stage418h/job418h.sh"
