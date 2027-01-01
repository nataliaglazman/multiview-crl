#!/bin/bash
# Stage 480's job on made-up people (420, of whom 300 for training): the whole job; the same with a saved result that is .02 off; with a file changed.   bash trial480.sh WORK
set -uo pipefail
S=$(cd "$(dirname "$0")" && pwd) W=$1 D=out/burden_feasibility_20261102 PY=/home/ng24/miniconda3/envs/monai_env/bin
[ ! -e "$W" ] || { echo "$W exists"; exit 1; }
R=$W/checkout/$D; mkdir -p "$R"/{adni,stage388/version-2,stage480}; cp "$S/../stage388/version-2/check2.py" "$R/stage388/version-2/"; cp "$S"/{RULES.md,load480.py,share480.py,recount480.py,words480.py,job480.sh,files480.json} "$R/stage480/"
export PATH=$PY:$PATH PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 S480_TRAIN=300 S480_PEOPLE=420 S480_SIDE=${2:-3}
python - "$R" <<'P'
import hashlib, json, sys
from pathlib import Path
import numpy as np
R = Path(sys.argv[1]); A, H = R / "adni", R / "stage480"; sys.path.insert(0, str(R / "stage388/version-2"))
import check2 as C
F = json.loads((H / "files480.json").read_text()); rng = np.random.default_rng(480); n, t = 420, 300
z = rng.standard_normal((n, 70)); own = np.array_split(np.arange(6, 70), 16)
def net(holds, wide, private=0):   # two scans' codes that hold these factors, each with errors of its own
    a, b = rng.standard_normal((len(holds), wide)), rng.standard_normal((private, wide)) if private else None
    return np.stack([z[:, holds] @ a + 1.2 * rng.standard_normal((n, len(holds))) @ a * .3 + (rng.standard_normal((n, private)) @ b if private else 0) + .5 * rng.standard_normal((n, wide)) for _ in range(2)]).astype(np.float32)
ids = np.array([f"made{i:04d}" for i in range(n)])
some = rng.permutation(np.arange(6, 70))
holds = {"usual 1 mm": 20, "RC 1 mm": 45, "usual 2 mm": 12, "LD 2 mm": 40, "tuned autoencoder": 8, "RC 2 mm": 14, "autoencoder + LD": 30, "LD after NP": 38, "LD's own numbers": 35}
got = {}
for k, files in F.items():
    for i, (path, _) in enumerate(files):
        p = A / path; p.parent.mkdir(parents=True, exist_ok=True)
        if k == "ids":
            np.save(p, ids)
        else:
            x = np.concatenate([net(np.r_[:6, own[r]], 32) for r in range(16)], 2) if k == "regions" else net(np.r_[:6, some[:holds[k]]], 256 if k.startswith("LD's") else 512, 20 if "LD" in k or "RC" in k else 0)
            got.setdefault(k, []).append(x)
            if k == "LD after NP":
                np.savez(p, clean=x)
            elif k.startswith("LD's"):
                y = np.concatenate(list(x), 1); np.savez(p, train=y[:t], rest=y[t:], ids=hashlib.sha256("\n".join(ids[:t]).encode()).hexdigest())
            else:
                cut = {"train": slice(0, t), "val": slice(t, t + 70), "test": slice(t + 70, n)}
                np.savez(p, **{f"ids_{s}": ids[c] for s, c in cut.items()}, **{f"code_{s}": x[:, c] for s, c in cut.items()})
        files[i][1] = hashlib.sha256(p.read_bytes()).hexdigest()[:12]
(H / "files480.json").write_text(json.dumps(F))
np.savez(R / "codes.npz", is_new=np.arange(n) >= t, reg=np.stack(got["regions"]), whole=np.stack(got["usual 1 mm"]), extra_tuned_autoencoder=np.stack(got["tuned autoencoder"]))
P
python "$R/stage388/version-2/check2.py" real "$R/codes.npz" "$R/stage480/saved388.json" > "$W/first.log" 2>&1; tail -c 300 "$W/first.log" | tr '\n' ' '; echo
(cd "$R/stage480" && sha256sum RULES.md *.py *.json job480.sh > sent.sha256)
J="bash $R/stage480/job480.sh" O=$R/adni/stage480; time $J; cat "$O/result.txt"
rm "$O/DONE"; mv "$O/again" "$O/again_first"; cp "$R/stage480/saved388.json" "$W/keep.json"
python - "$R/stage480/saved388.json" <<'P'
import json, sys
d = json.load(open(sys.argv[1])); d["rows"][1]["own_part"]["whole_of_second"]["share"] += .02; json.dump(d, open(sys.argv[1], "w"))
P
(cd "$R/stage480" && sha256sum RULES.md *.py *.json job480.sh > sent.sha256); echo "--- a saved share .02 off:"; $J | tail -n 4
cp "$W/keep.json" "$R/stage480/saved388.json"; (cd "$R/stage480" && sha256sum RULES.md *.py *.json job480.sh > sent.sha256)
rm -r "$O/parts"; f=$R/adni/stage418p/targets_local.npz; cp "$f" "$W/keep.npz"; echo x >> "$f"; echo "--- a changed file:"; $J | tail -n 1; cp "$W/keep.npz" "$f"
