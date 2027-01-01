#!/bin/bash
# Stage 500 on made-up scans (lab PC): stage 493's made-up world, whose 2 mm scans have 32 voxels.   bash trial500.sh WORLD        (a copy of /data/natalia/stage493_trial/world)
set -uo pipefail
S=$(cd "$(dirname "$0")" && pwd); D=out/burden_feasibility_20261102 PY=/home/ng24/miniconda3/envs/monai_env/bin/python W=$1
M=$W/checkout; R=$M/$D; [ -s "$R/adni/stage481/asked_B.npz" ] || { echo "no made-up world"; exit 1; }
rm -rf "$R/stage500" "$R/adni/stage500"; mkdir -p "$R"/{stage500,stage330,stage492} "$R/adni/stage500/logs"
cp "$S"/*.py "$S"/check500.sh "$S"/RULES.md "$R/stage500/"; cp "$S"/../stage492/{score492,recount492}.py "$R/stage492/"; (cd "$R/stage492" && sha256sum *.py > frozen.sha256)
$PY - "$R" <<'EOT'
import sys
from pathlib import Path
import numpy as np
R = Path(sys.argv[1]); d = np.load(R / "adni/stage481/asked_B.npz"); shape = tuple(int(i) for i in d["shape_0"])
at = np.stack(np.unravel_index(d["brain_0"], shape), 1)
def parted(cuts):   # regions of equal size: the brain's voxels cut along each axis in turn
    label = np.zeros(len(at), int)
    for axis, k in enumerate(cuts):
        new = np.empty(len(at), int)
        for g in np.unique(label):
            on = np.flatnonzero(label == g)
            on = on[np.argsort(at[on, axis], kind="stable")]
            for j, part in enumerate(np.array_split(on, k)):
                new[part] = g * k + j
        label = new
    full = np.full(shape, -1, np.int16)
    full.ravel()[d["brain_0"]] = label
    full[:, :, at[:, 2].min() + 1] = -1   # some places outside all regions
    return full
m = {"GEO16": parted((2, 2, 4)), "GEO64": parted((4, 4, 4))}
np.savez(R / "stage330/maps330.npz", **m)
print("made-up regions", shape, len(d["brain_0"]), "voxels of brain")
EOT
touch "$R/adni/stage500/logs/lists500_protocol.done"   # the made-up people have no scanner table
export PATH=$W/bin:$PATH S409_TRAIN=72 S409_PROCS=2 S476_TRIAL=1 S476_STEP=200 S481_WANTED=${WANTED:-.30} S500_WORK=$W/work500 S500_MOST=${MOST:-49}   # fewer numbers than the 50 people that the step is fitted on, as on the real data; with more, the shortest trip is rounding noise in both programs
sed -i -e '/^for pair in/,/^done/d' -e 's# stage418u/frozen_u.sha256##' -e 's/--jobs 16/--jobs 5/g; s/--jobs 8/--jobs 3/; s/--jobs 6/--jobs 2/; s/--jobs 2 \&\& piece 1 lists500 protocol/--jobs 1 \&\& piece 1 lists500 protocol/; s/piece 16 /piece 4 /g' "$R/stage500/check500.sh"
(cd "$R/stage500" && sha256sum *.py *.sh RULES.md > frozen.sha256)
bash "$R/stage500/check500.sh" 2>&1 | cut -c1-300
echo; cut -c1-330 "$R/adni/stage500/answer.txt"; echo; cat "$R/adni/stage500/recount.txt"; cat "$R/adni/stage500/recount_lists.json"; cut -c1-600 "$R/adni/stage500/made_numbers.json"
echo TRIAL DONE
