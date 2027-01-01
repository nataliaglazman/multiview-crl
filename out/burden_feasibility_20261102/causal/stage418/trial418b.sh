#!/bin/bash
# Stage 418: attempt C on stage 409's made-up world (its folder with 'out' as argument), processor only.   bash trial418.sh WORLD N_TRAIN
set -uo pipefail
S=$(cd "$(dirname "$0")" && pwd) W=${1:?} D=out/burden_feasibility_20261102; cd "$W" || exit 1
export PATH=/home/ng24/miniconda3/envs/monai_env/bin:$PATH S409_TRAIN=$2 S409_PROCS=4 S418_THREADS=4
mkdir -p "$D/stage418b"; cp "$S"/{AMENDMENT.md,predict418.py,look418.py,job418b.sh} "$D/stage418b/"
sed -i "s/banks.sha256:[0-9a-f]*/banks.sha256:$(sha256sum "$D/stage364/banks.sha256" | cut -c1-12)/" "$D/stage418b/job418b.sh"
(cd "$D/stage418b" && sha256sum AMENDMENT.md predict418.py look418.py job418b.sh > frozen_b.sha256)
bash "$D/stage418b/job418b.sh"
