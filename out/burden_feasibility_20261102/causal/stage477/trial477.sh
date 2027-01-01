#!/bin/bash
# Stage 477's jobs on made-up scans (stage 364's rehearsal folder: 150 training people, 68 others, 48 voxels), processor or this PC's card.
#   bash trial477.sh WORK build | asked | train "A1 B1 C1 D1"        one step at a time; WORK: a new folder for build
set -uo pipefail
S=$(cd "$(dirname "$0")" && pwd) W=$1 what=$2 C=$(cd "$(dirname "$0")/.." && pwd) D=out/burden_feasibility_20261102
export PATH=/home/ng24/miniconda3/envs/monai_env/bin:$PATH PYTHONDONTWRITEBYTECODE=1 PYTHONWARNINGS=ignore MALLOC_MMAP_MAX_=0 MALLOC_TRIM_THRESHOLD_=100000000000
echo 600 > /proc/self/oom_score_adj; ulimit -c 0
if [ "$what" = build ]; then
    [ ! -e "$W" ] || { echo "$W exists"; exit 1; }
    mkdir -p "$W"; cp -r ~/s364_mock2/checkout "$W/checkout"
    R=$W/checkout/$D; rm -rf "$R/adni/stage364/"{hidden,parts,logs,result.*,DONE_score}
    for x in stage409b:409 stage384:384 stage406:406 stage400:400 stage376:376 stage371:371 stage375:375 stage344:344 stage339:339 stage328:328 stage331:331 stage323:323 stage318:318 stage208:208 stage410:410 stage415:415 stage301:301 stage305:305 stage333:333 stage260:260 stage187:187 stage281:281 stage355:355 stage364:364; do
        mkdir -p "$R/${x%%:*}"; cp "$C/stage${x##*:}"/*.{py,sh} "$R/${x%%:*}/" 2> /dev/null; done
    mkdir -p "$R"/stage304 "$R"/stage418p "$R"/stage418p31 "$R/adni"/{stage212,stage418p,stage115/vendor}; cp -r "$C/stage304/quick" "$R/stage304/"; cp "$C"/stage418/l1/* "$R/stage418p/" 2> /dev/null; cp "$C"/stage418/l31/*.{py,sh,sha256,md} "$R/stage418p31/"
    (cd "$R/adni/stage355" && sha256sum bank_spots32/* bank_spots32x4/* 2> /dev/null) > "$R/stage364/banks.sha256"
    python - "$R/adni" <<'P'
import sys, numpy as np
from pathlib import Path
a = Path(sys.argv[1]); at = np.arange(48) // 24
np.savez(a / "stage212/parcels212.npz", GEO256=(at[:, None, None] * 4 + at[None, :, None] * 2 + at[None, None, :]).astype(np.int16))
P
    echo built; exit 0
fi
cd "$W/checkout" || exit 1
R=$D H=$D/stage477 A=$D/adni O=$D/adni/stage477; mkdir -p "$H" "$O"; cp "$S"/{RULES.md,*.py,job_*.sh} "$H/"
sum=$(sha256sum $D/stage364/banks.sha256 | cut -c1-12); sed -i "s/banks.sha256:d1ec770d34d4/banks.sha256:$sum/" "$H"/job_*.sh
export S409_TRAIN=150 S409_PROCS=4 S418_PATTERNS=130 S477_LOCAL=130 S477_LEVELS=20 S477_PARTS=2 S477_THREADS=2 S477_BOXES_SHA=$(sha256sum $A/stage212/parcels212.npz | cut -c1-12)
if [ "$what" = asked ]; then
    export CUDA_VISIBLE_DEVICES=
    [ -s "$A/stage418p/targets_local.npz" ] || { P=$(sed -n 's/^export PYTHONPATH=//p' "$H/job_asked477.sh"); L1=$D/stage418p; export D A H L1; PYTHONPATH=$(eval echo "$P") python $L1/targets418.py local --adni "$A" --out "$A/stage418p/targets_local.npz" | cut -c1-300; (cd "$A/stage418p" && sha256sum targets_local.npz > targets_local.npz.sha256); }
    (cd "$H" && sha256sum RULES.md *.py job_asked477.sh > frozen_1.sha256)
    bash "$H/job_asked477.sh"
else
    export CUDA_VISIBLE_DEVICES=${CARD:-0}
    grep -q "^C IS TRAINED" "$O/asked.txt" || echo "C IS TRAINED" >> "$O/asked.txt"; touch "$O/DONE_asked"
    (cd "$H" && sha256sum RULES.md *.py job_train477.sh > frozen_2.sha256)
    export S477_STEPS=${T:-100} S477_EVERY=$((${T:-100} / 2)) S477_SAVE=10 S477_REBUILD=20 S477_LOOK=$((${T:-100} / 2))
    for j in $3; do bash "$H/job_train477.sh" "${j:0:1}" "${j:1:1}" > "$W/train_$j.log" 2>&1 & done; wait
    tail -n 2 $(for j in $3; do echo "$W/train_$j.log"; done) | cut -c1-400
fi
