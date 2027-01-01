#!/bin/bash
# Stage 488's job on made-up people, with pc488.sh from copying to deleting, and only the listed files.   bash trial488.sh [JOBS]
# Needs stage 482's rehearsal (/data/natalia/stage482_trial: made-up checkout `four`, group results `back_trial`); changes nothing there.
set -uo pipefail
S=$(cd "$(dirname "$0")" && pwd) OLD=/data/natalia/stage482_trial T=/data/natalia/stage488_trial D=out/burden_feasibility_20261102 W=/dev/shm/stage488_private_trial PY=/home/ng24/miniconda3/envs/monai_env/bin/python
F=$T/checkout P=$T/stage; umask 077
[ ! -e "$W" ] || { echo "$W exists"; exit 1; }
if [ ! -e "$F" ]; then
    mkdir -p "$T" && cp -rs $OLD/four/checkout "$F" || exit 1
    "$PY" - "$F/$D/adni" "$T/weights.pt" <<'END' || exit 1
import json, sys
from pathlib import Path
import numpy as np, torch
A, W = Path(sys.argv[1]), sys.argv[2]
name = "adni_n4_96_codebatch_predict0_{}c512_20k_j1p5_aeenc_scanonly_s42_step20000.npz"
with np.load(A / "stage333/exports" / name.format("")) as d: x = {k: d[k] for k in d.files}
rng = np.random.default_rng(488)
for k in x:
    if k.startswith("code"): x[k] = (x[k] + rng.normal(0, .4 * x[k].std(), x[k].shape)).astype(np.float32)
f = A / "stage481/exports" / name.format("aimalign481_"); f.parent.mkdir(parents=True)
x["meta"] = np.array(json.dumps({"run": f.stem.rsplit("_step", 1)[0], "step": 20000})); np.savez(f, **x)
w, b = (rng.normal(size=(60, 512)) * np.geomspace(1, .1, 60)[:, None] / 20).astype(np.float32), rng.normal(size=60).astype(np.float32)
torch.save({"small": {f"say.{v}.{k}": torch.as_tensor(y) for v in (0, 1) for k, y in (("weight", w), ("bias", b))}, "step": 20000}, W)
turn, code = np.linalg.qr(np.random.default_rng(398).standard_normal((60, 60)))[0], np.concatenate([x[f"code_{s}"] for s in ("train", "val", "test")], axis=1).astype(float)
n = x["code_train"].shape[1]
said = [((c - c[:n].mean(0)) / (c[:n].std(0, ddof=1) + 1e-6) @ w.astype(float).T + b) @ turn for c in code]
(A / "stage486/local").mkdir(parents=True); np.savez(A / "stage486/local/set_said.npz", t1=said[0], flair=said[1])
import os
sys.path[:0] = [str(A.parent / "stage384")]
held = np.arange(code.shape[1])
json.dump({"held": None}, open(A / "stage486/made.json", "w"))
END
fi
mkdir -p "$P/known482"; cp "$S"/{RULES.md,graph488.py,brain488.py,recount488.py,recount434.py,answer488.py,job488.sh,pc488.sh,files.txt} "$P/"
cp $OLD/back_trial/result.json "$P/known482/result.json"; cp $OLD/back_trial/brain/result.json "$P/known482/brain_result.json"
cd "$F" || exit 1
A=$D/adni; for job in $D/stage433/job433.sh $D/stage434/job434.sh; do grep -E '^check [$e]' $job | while read -r _ file sum; do file=${file//'$A'/$A}; file=${file//'$D'/$D}; [ "$(sha256sum "$file" | cut -c1-12)" = "$sum" ] && echo "$file $sum"; done; done | sort -u > "$P/on_cluster.txt"
while IFS= read -r f; do [ -f "$f" ] && echo "$f"; done < "$S/files.txt" > "$T/have.txt"
mkdir -m 700 $W && mkdir $W/checkout $W/tmp && tar -chf - --files-from="$T/have.txt" | tar -xf - -C $W/checkout || exit 1
export W488=$W B488=$T/back REHEARSAL=1 S409_TRAIN=250 S433_ANY=1 S434_ANY=250 S488_JOBS=${1:-3} S488_WEIGHTS=$T/weights.pt PATH=/data/natalia/stage418_trial/bin:$PATH
# the made-up stage 486 file: the agreement number by number in the made-up unseen people, by plain means
H=$D/stage433; eval "P433=\"$(sed -n 's/^export PYTHONPATH=//p' "$D/stage433/job433.sh")\""
(cd $W/checkout && PYTHONPATH=$P433 "$PY" - "$A" <<'END') || exit 1
import json, sys
from pathlib import Path
import numpy as np, read384 as Q
A = Path(sys.argv[1]); O = A / "stage384"
p = Q.people_of(O, "all"); r = p.rows[p.held]
def same(a, b):
    a, b = a - a.mean(0), b - b.mean(0)
    return float(((a * b).sum(0) / np.sqrt((a**2).sum(0) * (b**2).sum(0))).mean())
with np.load(A / "stage486/local/set_said.npz") as d: said = same(d["t1"][r], d["flair"][r])
with np.load(next((A / "stage481/exports").glob("*.npz"))) as d: x = np.concatenate([d[f"code_{s}"] for s in ("train", "val", "test")], axis=1).astype(float)
f = A / "stage486/made.json"; f.unlink(); f.write_text(json.dumps({"mean correlation number by number": {"said": said, "new": same(x[0][r], x[1][r])}}))
END
cd "$P" && sha256sum RULES.md graph488.py brain488.py recount488.py recount434.py answer488.py job488.sh pc488.sh files.txt on_cluster.txt known482/*.json > frozen.sha256
bash pc488.sh run; bash pc488.sh keep; bash pc488.sh wipe
