#!/bin/bash
# Attempt L's job scripts on made-up scans, processor only.   bash trial_l.sh WORK small|real ARMS
#   small: 32 voxels, 500 steps; killed after a save and started again; a third start; a run that rule 6 stops; the aim at weight 0 against stage 415.   real: 96 voxels and stage 212's real boxes, 50 steps.
set -uo pipefail
S=$(cd "$(dirname "$0")" && pwd); C=$(cd "$S/../.." && pwd); cd "$S/../../../../.." || exit 1
ROOT=$PWD D=out/burden_feasibility_20261102 PY=/home/ng24/miniconda3/envs/monai_env/bin/python W=$1 SIZE=$2 ARMS=$3
[ ! -e "$W" ] || { echo "$W exists"; exit 1; }
export PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=4 S418_THREADS=4 S409_PROCS=2
M=$W/checkout; R=$M/$D; mkdir -p "$R"/adni/{logs,runs,stage212,stage418h,stage340} "$W/bin" "$M/out/regional_pilot_20261028"
for x in stage409b:409 stage355:355 stage340:340 stage343:343 stage345:345 stage330:330 stage317:317 stage305:305 stage281:281 stage260:260 stage222:222 stage251:251 stage187:187 stage288:288 stage384:384 stage301:301 stage228:228 stage364:364 stage415:415 stage406:406 stage400:400 stage376:376 stage371:371 stage375:375 stage344:344 stage339:339 stage328:328 stage331:331 stage323:323 stage318:318 stage208:208 stage410:410; do
    mkdir -p "$R/${x%%:*}"; cp "$C/stage${x##*:}"/*.{py,sh,sha256} "$R/${x%%:*}/" 2> /dev/null; done
mkdir -p "$R/stage90" "$R/stage418p"; cp /data/natalia/stage415_trial/in/adni_width.py "$R/stage90/"; cp "$ROOT/$D/panel_check.py" "$R/stage90/" 2> /dev/null; ls "$R/stage90"
cp "$S"/{RULES_L.md,runl418.py,aim418.py,targets418.py,warm.py,local415.py,local418.py,real_k418.py,levels_real418.py,one418.py,look418.py,levels418.py,predict418.py,job_train418p.sh,job_make418p.sh} "$R/stage418p/"
cp $D/*.py "$R/"; rm -f "$R/adni_width.py"; cp -r $D/reference "$R/reference"; ln -s "$ROOT/out/regional_pilot_20261028/shim" "$M/out/regional_pilot_20261028/shim"
for p in training models data eval utils; do ln -s "$ROOT/$p" "$M/$p"; done
"$PY" - "$R/adni" "$SIZE" "$C" <<'EOT'
import sys
from pathlib import Path
import numpy as np
a, size, rng, n0 = Path(sys.argv[1]), sys.argv[2], np.random.default_rng(4), 0
e = 32 if size == "small" else 96
b = a / "bank_n4_96"; b.mkdir(); (b / "bank_meta.json").write_text("{}")
for split, n in (("train", 72), ("val", 34), ("test", 34)):
    shared = rng.standard_normal((n, 4, 4, 4), dtype=np.float32).repeat(e // 4, 1).repeat(e // 4, 2).repeat(e // 4, 3)
    for view, sign in (("t1", 1), ("flair", -1)):
        x = sign * shared + .4 * rng.standard_normal(shared.shape, dtype=np.float32)
        x[:, :3] = 0
        np.save(b / f"{split}_{view}.npy", x.astype(np.float16))
    np.save(b / f"{split}_ids.npy", np.array([f"made{n0 + i:04d}" for i in range(n)])); n0 += n
at = np.arange(32) // 16
if size == "small":
    np.savez(a / "stage212/parcels212.npz", GEO256=(at[:, None, None] * 4 + at[None, :, None] * 2 + at[None, None, :]).astype(np.int16))
EOT
[ "$SIZE" = real ] && cp "$BOXES" "$R/adni/stage212/parcels212.npz"
sed -i -e '/^for pair in stage409b/,/^done/d' "$R/stage418p/job_make418p.sh"; sed -i -e '/^for pair in stage305/,/^done/d' "$R/stage418p/job_train418p.sh"
(cd "$R/stage418p" && sha256sum RULES_L.md *.py *.sh > frozen_p.sha256)
printf '#!/bin/bash\nexport OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4\ncase "$1 ${2:-}" in *whole415.py" train"|*runl418.py" train") exec %s %s/det301.py "$@" ;; esac\nexec %s "$@"\n' "$PY" "$W/bin" "$PY" > "$W/bin/python"; chmod +x "$W/bin/python"
cp "$C/stage301/det301.py" "$W/bin/"; export PATH=$W/bin:$PATH S409_TRAIN=72
cd "$M" || exit 1
A=$D/adni O=$D/adni/stage418p SHIM=out/regional_pilot_20261028/shim:. T=500 E=100
[ "$SIZE" = real ] && T=50 E=10
export S418_PATTERNS=32 S415_STEPS=$T S415_EVERY=$E S415_SAVE=$((E / 2)) S415_REBUILD=$E S415_AT="$E $T" S418_LOOK=$E S415_LIMIT=3000 S415_BOXES_SHA=$(sha256sum $A/stage212/parcels212.npz | cut -c1-12)
bash $D/stage418p/job_make418p.sh; cat $O/logs/make_*.log | cut -c1-500
N0=adni_n4_96_codebatch_predict0_small256w4_c512_20k_j1p5_aeenc_scanonly_s42 H=$D/stage415
mkdir -p "$R/stage304"; cp -r "$C/stage304/quick" "$R/stage304/"; mkdir -p "$R/stage333"; cp "$C/stage333/whole333.py" "$R/stage333/"
S415_BOXES=$A/stage212/parcels212.npz PYTHONPATH=$H:$D/stage333:$D/stage305:$D/stage90:$D:$SHIM python $H/whole415.py train 4 $A/bank_n4_96 $A/runs/$N0 cold $T $E --pool tail --t1key t1 --real --rotate 3 --patch-weight 0 \
    --contrastive-loss-type infonce --predict-weight 0 --content-units 512 --code-batches $E --code-neighbours 31 --keep-checkpoints --backbone ae --cut-residual --seed 42 --jitter 1.5 --resume-every $((E / 2)) > $A/logs/$N0.log 2>&1
echo "partner: $(tail -n 1 $A/logs/$N0.log)"
J="bash $D/stage418p/job_train418p.sh"
N3=${N0/_small256w4/}; S415_BOXES=$A/stage212/parcels212.npz PYTHONPATH=$D/stage301:$D/stage333:$D/stage305:$D/stage90:$D:$SHIM python $D/stage333/whole333.py train $A/bank_n4_96 $A/runs/$N3 cold $T $E --pool tail --t1key t1 --real --rotate 3 --patch-weight 0 \
    --contrastive-loss-type infonce --predict-weight 0 --content-units 512 --code-batches $E --code-neighbours 31 --keep-checkpoints --backbone ae --cut-residual --seed 42 --jitter 1.5 --resume-every $((E / 2)) > $A/logs/$N3.log 2>&1
echo "partner of arm 2: $(tail -n 1 $A/logs/$N3.log)"
first=${ARMS:0:1}
for arm in $(grep -o . <<< "$ARMS"); do
    if [ "$SIZE" = small ] && [ "$arm" = "$first" ]; then
        setsid $J $arm 42 > "$W/job.log" 2>&1 & pid=$!
        for i in $(seq 9000); do ls $A/runs/*418_*/model_00200.pt > /dev/null 2>&1 && break; kill -0 $pid 2> /dev/null || break; sleep .1; done
        kill -9 -- "-$pid"; pkill -9 -f "^[^ ]*python $W/bin/det301.py .*418_"; wait $pid 2> /dev/null; echo "killed after step 200; seconds kept: $(cat $O/seconds_${arm}42)"
    fi
    $J $arm 42 >> "$W/job.log" 2>&1; $J $arm 42 | tail -n 1 | cut -c21-
done
cut -c1-420 "$W/job.log"; ls $O/exports $A/runs; grep -ac 'continued on' $A/logs/*418_*.log
grep -aE "^(scans of stage|step +[0-9]+ val)" $A/logs/*418_*.log | sed 's/.*s42.log://' | cut -c1-200
[ "$SIZE" = small ] || { grep -aE "s/step" $A/logs/*418_*.log | sed 's/.*s42.log://' | tail -n 3; exit 0; }
"$PY" - "$O/exports" <<'EOT'
import sys, json, numpy as np
from pathlib import Path
for f in sorted(Path(sys.argv[1]).glob("*.npz")):
    d = np.load(f); print(f.name[33:75], json.loads(str(d["meta"]))["step"], {k: d[k].shape for k in d.files if k.startswith("code")}, [round(float(d["code_test"][v].std()), 4) for v in (0, 1)])
EOT
# rule 5: a bar that no run reaches
# the aim at weight 0 trains stage 415's network
sed -i 's/^WEIGHT, AIMS = 4.0/WEIGHT, AIMS = 0.0/' $D/stage418p/aim418.py; N=${N0/small256w4/aimboth418_small256w4_zero}; Z=$A/runs/zero/${N0/_small256w4/_aimboth418_small256w4}; mkdir -p $A/runs/zero
S415_BOXES=$A/stage212/parcels212.npz PYTHONPATH=$D/stage418p:$D/stage305:$D/stage90:$D:$SHIM python $D/stage418p/runl418.py train $O/targets_local.npz $A/bank_n4_96 $Z cold $T $E --pool tail --t1key t1 --real --rotate 3 --patch-weight 0 \
    --contrastive-loss-type infonce --predict-weight 0 --content-units 512 --code-batches $E --code-neighbours 31 --keep-checkpoints --backbone ae --cut-residual --seed 42 --jitter 1.5 --resume-every $((E / 2)) > $W/zero.log 2>&1; tail -n 1 $W/zero.log
"$PY" - $A/runs/$N0 $Z $(ls -d $A/runs/*aimboth418_small256w4_c512* | head -1) <<'EOT'
import sys, torch
a, b, c = (torch.load(f"{r}/model_00500.pt", map_location="cpu")["model"] for r in sys.argv[1:])
gap = lambda x, y: max(float((x[k].float() - y[k].float()).abs().max()) for k in x)
print("AIM AT 0 against stage 415, largest gap of the weights:", gap(a, b), "; with the aim:", gap(a, c))
EOT
sed -i 's/^WEIGHT, AIMS = 0.0/WEIGHT, AIMS = 4.0/' $D/stage418p/aim418.py
rm -f $O/DONE_${first}42; for f in $A/runs/*418_* $A/logs/*418_*.log; do mv "$f" "$f.kept"; done
sed -i 's/HALF_RIGHT, LOOK_AT = .5/HALF_RIGHT, LOOK_AT = 1.5/' $D/stage418p/runl418.py; (cd $D/stage418p && sha256sum RULES_L.md *.py *.sh > frozen_p.sha256)
echo "RULE 5: $($J $first 42 | tail -n 1 | cut -c1-250)"; echo "again: $($J $first 42 | tail -n 1 | cut -c1-250)"
{ echo x >> $O/targets_local.npz; echo "SPOILT targets: $($J $first 42 | tail -n 1 | cut -c1-200)"; }
