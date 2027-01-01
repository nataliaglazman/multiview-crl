#!/bin/bash
# Stage 418: the scattered draw's job on stage 355's made-up scans (the world of trial418e.sh fresh).   bash trial418s.sh WORLD409/fresh N_TRAIN
set -uo pipefail
S=$(cd "$(dirname "$0")" && pwd) W=${1:?} D=out/burden_feasibility_20261102; cd "$W" || exit 1
echo 600 > /proc/self/oom_score_adj; ulimit -c 0
export PATH=/home/ng24/miniconda3/envs/monai_env/bin:$PATH S409_TRAIN=$2 S409_PROCS=4 S418_THREADS=4
mkdir -p "$D/stage418s"; cp "$S"/{RULES_SCATTER.md,scatter418.py,local418.py,real_k418.py,levels_real418.py,levels418.py,one418.py,look418.py,predict418.py,job418s.sh} "$D/stage418s/"
for s in 406 400 376 371 375 344 339 328 331 323 318 304 208 410; do [ -e "$D/stage$s" ] || ln -s "$S/../stage$s" "$D/stage$s"; done
sed -i -e "s/banks.sha256:[0-9a-f]*/banks.sha256:$(sha256sum "$D/stage364/banks.sha256" | cut -c1-12)/" -e "s/place.json\" | cut -c1-12)\" = [0-9a-f]*/place.json\" | cut -c1-12)\" = $(sha256sum "$D/adni/stage355/place.json" | cut -c1-12)/" -e 's/--procs 16/--procs 6/' -e 's/^timeout 1200 bash.*$//' "$D/stage418s/job418s.sh"
(cd "$D/stage418s" && sha256sum RULES_SCATTER.md scatter418.py local418.py real_k418.py levels_real418.py levels418.py one418.py look418.py predict418.py job418s.sh > frozen_s.sha256)
bash "$D/stage418s/job418s.sh"
