#!/bin/bash
# job_train.sh on made-up scans, in a folder laid out like the cluster's checkout:   ADNI_WIDTH=<folder with adni_width.py> bash mock350.sh WORK
# Seed 42 is first trained as stage 288 did (stage 267's trainer and its own loader). The job is killed inside its second run, started again, and a
# third time; then a job whose reference log is another run's must refuse to train. Deterministic algorithms throughout, so equal means every bit.
set -uo pipefail
cd "$(dirname "$0")/../../../.." || exit 1
ROOT=$PWD D=out/burden_feasibility_20261102 C=$PWD/out/burden_feasibility_20261102/causal PY=/home/ng24/miniconda3/envs/monai_env/bin/python W=$1
[ ! -e "$W" ] || { echo "$W exists"; exit 1; }
echo 600 > /proc/self/oom_score_adj
export PYTHONDONTWRITEBYTECODE=1
M=$W/checkout; R=$M/$D; mkdir -p "$R"/{stage350,stage305,stage267,stage228,stage90,adni/logs,adni/runs} "$W/bin" "$M/out/regional_pilot_20261028"
cp "$C"/stage350/{net350.py,job_train.sh,rules350.md} "$R/stage350/"; cp "$C/stage305/region305.py" "$R/stage305/"; cp "$C"/stage267/{warm.py,vicreg267.py} "$R/stage267/"
cp "$C"/stage228/{warm.py,export228.py} "$R/stage228/"; cp "$ADNI_WIDTH/adni_width.py" "$R/stage90/"; cp $D/*.py "$R/"; rm -f "$R/adni_width.py"; cp -r $D/reference "$R/reference"
ln -s "$ROOT/out/regional_pilot_20261028/shim" "$M/out/regional_pilot_20261028/shim"
for p in training models data eval utils; do ln -s "$ROOT/$p" "$M/$p"; done
"$PY" - "$W/bank_n4_96" <<'EOT'
import json, sys
from pathlib import Path
import numpy as np
root, rng, number = Path(sys.argv[1]), np.random.default_rng(350), 0
root.mkdir(parents=True); (root / "bank_meta.json").write_text(json.dumps({"made": "mock350.sh"}))
for split, n in (("train", 72), ("val", 34), ("test", 34)):
    shared = rng.standard_normal((n, 6, 6, 6), dtype=np.float32).repeat(8, 1).repeat(8, 2).repeat(8, 3)
    for view, sign in (("t1", 1), ("flair", -1)):
        np.save(root / f"{split}_{view}.npy", (sign * shared + 0.4 * rng.standard_normal(shared.shape, dtype=np.float32)).astype(np.float16))
    np.save(root / f"{split}_ids.npy", np.array([f"made{number + i:04d}" for i in range(n)])); number += n
EOT
mkdir "$W/det"; cp "$C/stage301/det301.py" "$W/det/"  # alone in its folder: python puts a script's folder first, and stage301/ holds another warm.py
printf '#!/bin/bash\ncase "$1 ${2:-}" in *net350.py" train") exec %s %s/det/det301.py "$@" ;; esac\nexec %s "$@"\n' "$PY" "$W" "$PY" > "$W/bin/python"; chmod +x "$W/bin/python"
export PATH=$W/bin:$PATH S350_BANK=$W/bank_n4_96 S350_STEPS=60 S350_EVERY=20 S350_REBUILD=20 S350_PAUSE=1
cd "$M" || exit 1
A=$D/adni O=$D/adni/stage350 E=adni_n4_96_codebatch_predict0_c32_20k_j3_aeenc_scanonly SHIM=out/regional_pilot_20261028/shim:.
FLAGS=(--pool tail --t1key t1 --real --jitter 3 --rotate 3 --patch-weight 0 --contrastive-loss-type infonce --predict-weight 0 --content-units 32 --code-batches 20
    --code-neighbours 31 --keep-checkpoints --backbone ae --cut-residual)
own() { PYTHONPATH=$D/stage267:$D/stage90:$D:$SHIM OMP_NUM_THREADS=2 "$PY" "$W/det/det301.py" "$D/stage267/warm.py" "$W/bank_n4_96" "$1" cold "$2" "$3" "${FLAGS[@]}" --seed "$4" > "$5" 2>&1; }
own "$A/runs/${E}_s42" 500 500 42 "$A/logs/${E}_s42.log"
own "$W/plain_s4" 60 20 4 "$W/plain_s4.log"
before=$(find "$A/runs/${E}_s42" "$A/logs" -type f -exec sha256sum {} + | sort | sha256sum)
setsid bash "$D/stage350/job_train.sh" a 3 4 >> "$W/job.log" 2>&1 & pid=$!
for i in $(seq 3000); do [ -e "$O/runs/${E}_s4/model_00020.pt" ] && break; kill -0 $pid 2> /dev/null || break; sleep .1; done
kill -9 -- "-$pid"; wait $pid 2> /dev/null; echo "killed; done marks: $(ls "$O"/DONE_* 2> /dev/null | wc -l)"
bash "$D/stage350/job_train.sh" a 3 4 >> "$W/job.log" 2>&1
marks=$(find "$O/exports" -type f -exec sha256sum {} + | sort | sha256sum)
bash "$D/stage350/job_train.sh" a 3 4 >> "$W/job.log" 2>&1
cut -c1-330 "$W/job.log"
[ "$marks" = "$(find "$O/exports" -type f -exec sha256sum {} + | sort | sha256sum)" ] && echo "a third start changes nothing" || echo "MOCK FAILS: a third start changed an export"
cp "$A/logs/${E}_s42.log" "$W/keep.log"; sed -i -E 's/^(step +300 global) [0-9.]+/\1 9.9/' "$A/logs/${E}_s42.log"
bash "$D/stage350/job_train.sh" b 5 | tail -n 1 | cut -c1-200; [ ! -e "$O/runs/${E}_s5" ] && echo "nothing trained after a failed check" || echo "MOCK FAILS: it trained"
cp "$W/keep.log" "$A/logs/${E}_s42.log"
[ "$before" = "$(find "$A/runs/${E}_s42" "$A/logs" -type f -exec sha256sum {} + | sort | sha256sum)" ] && echo "the old run is untouched" || echo "MOCK FAILS: the old run changed"
"$PY" - "$O" "$A" "$W" "$E" <<'EOT'
import json, sys
import numpy as np, torch
o, a, w, e = sys.argv[1:]
bad = []
load = lambda f: torch.load(f, map_location="cpu", weights_only=False)
def same(p, q):
    if isinstance(p, dict): return p.keys() == q.keys() and all(same(p[k], q[k]) for k in p)
    if isinstance(p, (list, tuple)): return len(p) == len(q) and all(map(same, p, q))
    return torch.equal(p, q) if torch.is_tensor(p) else True
r = json.load(open(f"{o}/repeat/a.json"))
if any(x != y for x, y in r["losses"].values()) or r["start"][0] != r["start"][1]: bad.append(r)
if not same(load(f"{o}/runs/{e}_s4/model_00060.pt"), load(f"{w}/plain_s4/model_00060.pt")): bad.append("seed 4 with the scans on the GPU, begun again, differs from the plain trainer's run")
if same(load(f"{o}/runs/{e}_s3/model_00060.pt"), load(f"{o}/runs/{e}_s4/model_00060.pt")): bad.append("two seeds are equal")
for s in (3, 4):
    c = json.load(open(f"{o}/curves/s{s}.json")); d = np.load(f"{o}/exports/{e}_s{s}_step{c['stop']:05d}.npz"); m = json.loads(str(d["meta"]))
    print("seed", s, "stops at", c["stop"], [round(x["heldout_loss"], 3) for x in c["curve"]], m["run"], m["step"], d["code_train"].shape)
    if m["step"] != c["stop"] or d["code_test"].shape != (2, 34, 32): bad.append(m)
print("MOCK TRAIN", "FAILS " + str(bad) if bad else "PASSES")
EOT
