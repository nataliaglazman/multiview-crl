#!/bin/bash
# The whole job on made-up people (lab PC): a linked copy of stage 433's made-up checkout, with made-up features. Nothing of ADNI.   bash trial496.sh [JOBS]
set -uo pipefail
S=$(cd "$(dirname "$0")" && pwd) OLD=/data/natalia/stage433_trial W=/data/natalia/stage496_trial D=out/burden_feasibility_20261102 PY=/home/ng24/miniconda3/envs/monai_env/bin/python
C=/home/ng24/projects/multiview-crl/out/burden_feasibility_20261102/causal
echo 600 > /proc/self/oom_score_adj; ulimit -c 0; umask 077
rm -rf "/data/natalia/stage496_trial"; mkdir -p "$W/bin"; cp -rs "$OLD/checkout" "$W/checkout" || exit 1
cd "$W/checkout" || exit 1
mkdir -p $D/stage496; cp "$S"/{RULES.md,known.json,say2mm.npz,heads496.py,score496.py,recount496.py,job496.sh} $D/stage496/
for s in 415 420 476 481; do mkdir -p "$D/stage$s"; for f in "$C/stage$s"/*.py; do [ -e "$D/stage$s/${f##*/}" ] || cp "$f" "$D/stage$s/"; done; done
printf '#!/bin/bash\nexec nice -n 10 %s "$@"\n' "$PY" > "$W/bin/python"; chmod +x "$W/bin/python"
export PATH=$W/bin:$PATH S409_TRAIN=250 S496_TRIAL=1 S476_TRIAL=1 S496_JOBS=${1:-4} S496_STEPS=400
"$PY" - "$D/adni" <<'END' || exit 1
import sys
from pathlib import Path
import numpy as np
A, r = Path(sys.argv[1]), np.random.default_rng(496)
who = np.load(A / "stage384/ids.npy"); n = len(who)
with np.load(A / "stage384/local/people.npz") as d: rows, y = d["rows"], d["y"]
known = r.normal(size=(n, y.shape[1])); known[rows] = (y - y.mean(0)) / y.std(0)
strong, only = r.normal(size=(n, 8)), r.normal(size=(n, 40))
x = np.empty((2, 256, n, 128), np.float32)
for v in range(2):
    code = np.hstack([strong * 3, known[:, :60] * (1.0 if v == 0 else .6), only * (1.0 if v == 0 else 0)])
    for b in range(256):
        x[v, b] = code @ (r.normal(size=(code.shape[1], 128)) / code.shape[1] ** .5) + 1.5 * r.normal(size=(n, 128)) + r.normal(size=128)
for f in ("stage384/features_S.npz", "stage384/local/S.npy"):   # links into older rehearsals: the link goes, not what it points to
    (A / f).unlink(missing_ok=True)
np.savez(A / "stage384/features_S.npz", features=x, ids=who)
flat = x.transpose(0, 2, 1, 3).reshape(2, n, -1)
np.save(A / "stage384/local/S.npy", np.stack([(f - f.mean(0)) @ (r.normal(size=(f.shape[1], 512)) / 100) for f in flat]).astype(np.float32))
(A / "stage493/local").mkdir(parents=True)
for name, k in (("D", 60), ("A", 50)):
    np.savez(A / f"stage493/local/set_{name}.npz", **{q: known[:, :k] + strong[:, :1] + g * r.normal(size=(n, k)) for q, g in (("t1", .8), ("flair", 1.1))})
# question 5: 2 mm codes of the networks, and the formula's numbers before and after turning down
many = int(__import__("os").environ["S409_TRAIN"])
name = "adni_n4_96_codebatch_predict0{}_c512_20k_j1p5_aeenc_scanonly_s{}_step20000.npz"
for mid, folder, seeds in (("_aimalign481", "stage481", (42,)), ("_aimalign481", "stage487", (1, 2)), ("", "stage333", (42, 1, 2))):
    (A / folder / "exports").mkdir(parents=True, exist_ok=True)
    for s in seeds:
        c = np.stack([(np.hstack([strong, known[:, :60 if mid else 20], r.normal(size=(n, 20))]) @ (r.normal(size=(88 if mid else 48, 512)) / 9) + .5 * r.normal(size=(n, 512))).astype(np.float32) for _ in range(2)])
        f = A / folder / "exports" / name.format(mid, s)
        f.unlink(missing_ok=True)
        np.savez(f, code_train=c[:, :many], code_val=c[:, many:many + 60], code_test=c[:, many + 60:])
for folder, file, k, t in (("stage476", "F", 120, 0.), ("stage481", "asked", 40, 1.)):
    size = np.linspace(1, .1, k) ** (1 + 2 * t)
    size, same = size / np.sqrt((size**2).mean()), np.hstack([strong, known[:, :min(k - 8, y.shape[1])]])
    same = np.hstack([same, r.normal(size=(n, k - same.shape[1]))])
    q = np.linalg.qr(np.random.default_rng(398).standard_normal((k, k)))[0]
    two = [same + np.linspace(.3, 3, k) * r.normal(size=(n, k)) for _ in range(2)]
    (A / folder / "local").mkdir(parents=True, exist_ok=True)
    (A / folder / f"local/set_{file}.npz").unlink(missing_ok=True)
    np.savez(A / folder / f"local/set_{file}.npz", **{v: (x / x[:many].std(0) * size) @ q for v, x in zip(("t1", "flair"), two)})
print("made-up people", n)
END
(cd $D/stage496 && : > needs.txt && sha256sum RULES.md known.json say2mm.npz heads496.py score496.py recount496.py job496.sh needs.txt > frozen.sha256)
bash "$D/stage496/job496.sh" 2>&1 | cut -c1-320
echo; head -40 "$D/adni/stage496/answer.txt" 2> /dev/null | cut -c1-260
