#!/bin/bash
# Stage 493, part 1, on made-up scans (lab PC): stage 481's rehearsal world, with made-up 1 mm scans whose averages are its 2 mm scans.   bash trial493.sh WORK
set -uo pipefail
S=$(cd "$(dirname "$0")" && pwd); D=out/burden_feasibility_20261102 PY=/home/ng24/miniconda3/envs/monai_env/bin/python W=$1 OLD=/data/natalia/stage481_trial/two/checkout
M=$W/checkout; R=$M/$D
if [ ! -e "$M" ]; then
    mkdir -p "$W/bin"; cp -a "$OLD" "$M"
    find "$R/adni" -type l | while read -r l; do t=$(readlink "$l"); case "$t" in "$OLD"/*) ln -sfn "$M/${t#"$OLD"/}" "$l" ;; esac; done
    printf '#!/bin/bash\nexec %s "$@"\n' "$PY" > "$W/bin/python"; chmod +x "$W/bin/python"
    $PY - "$R/adni" <<'EOT'
import sys
from pathlib import Path
import numpy as np
A = Path(sys.argv[1]); (A / "bank_n4_192").mkdir(); rng = np.random.default_rng(493)
for s in ("train", "val", "test"):
    np.save(A / f"bank_n4_192/{s}_ids.npy", np.load(A / f"bank_n4_96/{s}_ids.npy", allow_pickle=True))
    x = {v: np.load(A / f"bank_n4_96/{s}_{v}.npy").astype(np.float32) for v in ("t1", "flair")}
    out = {v: np.zeros((len(q), *(2 * n for n in q.shape[1:])), np.float16) for v, q in x.items()}
    for i in range(len(x["t1"])):
        loud = np.kron(rng.uniform(0, 1, (4, 4, 4)), np.ones((16, 16, 16)))   # how much 1 mm detail each region has: shared by the two scans
        for v, q in x.items():
            y = rng.normal(size=out[v].shape[1:]) * loud * .5
            y -= np.kron(y.reshape(32, 2, 32, 2, 32, 2).mean((1, 3, 5)), np.ones((2, 2, 2)))
            big = np.kron(q[i], np.ones((2, 2, 2)))
            out[v][i] = np.roll(big + np.where(big != 0, y, 0), (-1, 0, -1), (0, 1, 2))
    for v, q in out.items():
        np.save(A / f"bank_n4_192/{s}_{v}.npy", q)
(A / "stage276/exports").mkdir(parents=True)
(A / "stage276/exports/adni_n4_192_codebatch_predict0_c512_20k_j3_aeenc5_scanonly_s42_step20k.npz").write_bytes((A / "stage333/exports/adni_n4_96_codebatch_predict0_c512_20k_j1p5_aeenc_scanonly_s42_step00200.npz").read_bytes())
EOT
fi
export PATH=$W/bin:$PATH S409_TRAIN=72 S409_PROCS=2 S476_TRIAL=1 S476_STEP=200 S481_WANTED=.30
rm -rf "${R:?}/stage493" "${R:?}/adni/stage493"; mkdir -p "$R/stage493" "$R/adni/stage493/logs"
cp "$S"/*.py "$S"/*.sh "$S"/RULES.md "$R/stage493/" 2> /dev/null; touch "$R/stage493/RULES.md" "$R/adni/stage493/logs/check493_protocol.done"   # the made-up people have no scanner table
sed -i -e '/^for pair in/,/^done/d' -e 's# stage418u/frozen_u.sha256##' -e 's/--jobs 16/--jobs 6/; s/--jobs [36]\b/--jobs 3/g' "$R/stage493/check493.sh"
(cd "$R/stage493" && sha256sum *.py *.sh RULES.md > frozen.sha256)
bash "$R/stage493/check493.sh" 2>&1 | cut -c1-260
echo; cut -c1-260 "$R/adni/stage493/check.txt"; echo; cat "$R/adni/stage493/recount.txt"; cat "$R/adni/stage493/recount_numbers.json"
echo TRIAL DONE
