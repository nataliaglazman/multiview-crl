#!/bin/bash
# Stage 403: both training job scripts and the join, themselves, on made-up scans (stage 330's standin330.py) in a folder laid out like the cluster's checkout (after stage 352's mock352.sh).
#   bash mock403.sh WORK ADNI_WIDTH.py gPP...
# Stage 330's own job first trains the 32-number runs that the join compares with. The contrastive job is killed after a save (a pod moved by Run:ai), started again and a third time.
set -uo pipefail
cd "$(dirname "$0")/../../../.." || exit 1
ROOT=$PWD D=out/burden_feasibility_20261102 C=$PWD/out/burden_feasibility_20261102/causal PY=/home/ng24/miniconda3/envs/monai_env/bin/python W=$1 AW=$2; shift 2; n=$#
echo 600 > /proc/self/oom_score_adj
export PATH=$(dirname $PY):$PATH PYTHONDONTWRITEBYTECODE=1 PYTHONWARNINGS=ignore
M=$W/checkout R=$W/checkout/$D
mkdir -p "$R"/{stage403,stage352,stage330,stage301,stage228,stage90,adni} "$M/out/regional_pilot_20261028"
cp "$C"/stage403/{RULES.md,curve403.py,read403.py,job_c403.sh,job_a403.sh} "$R/stage403/"; cp "$C"/stage352/{regions352.py,curve352.py} "$R/stage352/"; cp "$C"/stage330/*.{py,sh,npz} "$R/stage330/"
cp "$C"/stage301/{warm.py,run_resumable.sh,resume301.py} "$R/stage301/"; cp "$C"/stage228/{warm.py,export228.py} "$R/stage228/"
cp $D/*.py "$R/"; rm -f "$R/adni_width.py"; cp "$AW" "$R/stage90/adni_width.py"; cp -r $D/reference "$R/"
ln -sfn "$ROOT/out/regional_pilot_20261028/shim" "$M/out/regional_pilot_20261028/shim"
for p in training models data eval utils; do ln -sfn "$ROOT/$p" "$M/$p"; done
A=$R/adni O=$R/adni/stage403
[ -e "$A/bank_n4_96/test_ids.npy" ] || PYTHONPATH=$R/stage330 $PY "$R/stage330/standin330.py" "$A" 64 34 34 || exit 1
[ -e "$A/stage330/DONE_cut" ] || { mkdir -p "$A/stage330/logs"; bash "$R/stage330/job_cut.sh" | tail -n 1; }
rm -rf "$A"/runs "$A"/logs "$A"/preempted "$A"/stage330/{ckpt,exports,curves,joined} "$A"/stage330/DONE_F16* "$O" "$W/job.log"
export S330_STEPS=100 S330_EVERY=20 S330_SAVE=10 S330_REBUILD=20 S330_PAUSE=1 S352_STEPS=100 S352_EVERY=20 S352_SAVE=10 S352_REBUILD=20 S352_PAUSE=1
SECONDS=0; bash "$R/stage330/job_train.sh" F16 42 "$@" | tail -n 1; echo "stage 330's own job (32 numbers): $SECONDS s"
setsid bash "$R/stage403/job_c403.sh" F16 42 "$@" >> "$W/job.log" 2>&1 & pid=$!
for i in $(seq 6000); do [ "$(ls "$O"/runs/*aeenc*/model_00020.pt 2> /dev/null | wc -l)" = $n ] && break; kill -0 $pid 2> /dev/null || break; sleep .1; done
kill -9 -- "-$pid"; wait $pid 2> /dev/null
echo "stopped the contrastive job; saves $(ls "$O"/runs/*aeenc*/resume.pt 2> /dev/null | wc -l) of $n; done marks $(ls "$O"/DONE_* 2> /dev/null | wc -l)"
bash "$R/stage403/job_c403.sh" F16 42 "$@" >> "$W/job.log" 2>&1
SECONDS=0; bash "$R/stage403/job_a403.sh" 42 "$@" >> "$W/job.log" 2>&1; echo "autoencoder job: $SECONDS s"
cut -c1-220 "$W/job.log" | grep -E "START|done, |JOB|stage 403"
echo "resume lines $(cat "$O"/logs/*aeenc*.log | grep -ac '^resumed at step'); folders outside stage403 touched by this stage's jobs: $(ls -d "$A"/runs/*c64* "$A"/logs/*c64* 2> /dev/null | wc -l)"
before=$(ls -l --time-style=full-iso "$O/exports" | sha256sum)
bash "$R/stage403/job_c403.sh" F16 42 "$@" | tail -n 1 | cut -c21-; bash "$R/stage403/job_a403.sh" 42 "$@" | tail -n 1 | cut -c21-
[ "$before" = "$(ls -l --time-style=full-iso "$O/exports" | sha256sum)" ] && echo "a third start changes nothing"
bash "$R/stage403/job_c403.sh" F16 1 "$1" | tail -n 1 | cut -c21-; bash "$R/stage403/job_c403.sh" F64 42 "$1" | tail -n 1 | cut -c21-   # refused: another seed, another arm
cd "$M" && PYTHONPATH=$D/stage403:$C/stage384:$C/stage305 $PY - "$A" "$@" <<'EOT'
import json, sys
from pathlib import Path
import numpy as np
import read403 as R, score305 as S

a, regions = Path(sys.argv[1]), tuple(sys.argv[2:])
o = a / "stage403"
R.Q.REGIONS, R.END, R.EVERY = regions, 100, 20
g = regions[0]
stop = json.loads((a / f"stage330/curves/F16_{g}_s42.json").read_text())["stop"]
code, ids, _ = S.export_of(a / f"stage330/exports/{R.OLD.format(g=g)}_step{stop:05d}.npz")
(a / "stage330/joined").mkdir(exist_ok=True)
S.save(a / "stage330/joined", "F16_s42", code, ids, {})
bad = []
# refused first: a contrastive run with another setting; an autoencoder that starts elsewhere
for kind, change in (("aeenc", ('"jitter": "3.0"', '"jitter": "6.0"')), ("aerecon", ('"heldout_loss": ', '"heldout_loss": 9'))):
    f = o / "runs" / R.RUN.format(g=g, kind=kind) / "report.json"
    keep = f.read_text()
    assert change[0] in keep, change
    f.write_text(keep.replace(change[0], change[1], 1))
    try:
        R.join(o, a); bad.append(f"a changed {kind} report was accepted")
    except SystemExit as e:
        print("refused:", str(e)[:230])
    f.write_text(keep)
    if (o / "join.json").exists(): bad.append("join.json written by a refused join")
R.join(o, a)
info = json.loads((o / "join.json").read_text())
for kind, form in (("C64", "aeenc"), ("A64", "aerecon")):
    d = np.load(o / f"joined/{kind}_s42.npz")
    if d["code_train"].shape != (2, 64, 64 * len(regions)) or d["code_test"].shape[1] != 34: bad.append((kind, d["code_train"].shape))
    for i, g in enumerate(regions):
        e = np.load(o / f"exports/{R.RUN.format(g=g, kind=form)}_step{info['stops, 64'][i]:05d}.npz")
        if not np.array_equal(e["code_val"], d["code_val"][:, :, 64 * i: 64 * (i + 1)]) or json.loads(str(e["meta"]))["step"] != info["stops, 64"][i]: bad.append((kind, g, "not the export at the contrastive stop"))
    if kind == "A64" and len(list((o / "exports").glob("*aerecon*_step*.npz"))) != 5 * len(regions): bad.append("autoencoder exports")
print(json.dumps(info)[:1800])
print("MOCK 403", "FAILS " + str(bad) if bad else "PASSES")
EOT
