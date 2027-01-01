#!/bin/bash
# Stage 443's first job and training job, the scripts themselves, on made-up scans (32 voxels; DEV=0 in front: on the graphics card): the rehearsal and the saved codes, both kinds, a kill after a save, a third start, spoilt inputs.   bash trialt443.sh WORK
set -uo pipefail
S=$(cd "$(dirname "$0")" && pwd); C=$S/..; cd "$S/../../../.." || exit 1
ROOT=$PWD D=out/burden_feasibility_20261102 PY=/home/ng24/miniconda3/envs/monai_env/bin/python W=$1 T=${T:-2} WIDTH=/data/natalia/stage415_trial/in/adni_width.py
[ ! -e "$W" ] || { echo "$W exists"; exit 1; }
export PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=${DEV-} OMP_NUM_THREADS=2
M=$W/checkout; R=$M/$D; mkdir -p "$R"/{stage443,stage421,stage415,stage406,stage400,stage384,stage276,stage90,adni/logs,adni/runs,adni/stage406,adni/stage313/exports,adni/stage315/exports} "$W/bin" "$M/out/regional_pilot_20261028"
cp "$S"/{NOTES.md,check443.py,export443.py,job_first443.sh,job_train443.sh} "$R/stage443/"; cp "$C"/stage421/{local421.py,warm.py,whole421.py,boxes421.npz} "$R/stage421/"; cp "$C"/stage415/local415.py "$R/stage415/"
cp "$C"/stage276/{warm.py,export276.py} "$R/stage276/"; cp "$WIDTH" "$R/stage90/"; cp "$C/stage406/export406.py" "$R/stage406/"; cp "$C/stage400/export400.py" "$R/stage400/"; cp "$C/stage384/export384.py" "$R/stage384/"
cp $D/*.py "$R/"; rm -f "$R/adni_width.py"; cp -r $D/reference "$R/reference"; ln -s "$ROOT/out/regional_pilot_20261028/shim" "$M/out/regional_pilot_20261028/shim"
for p in training models data eval utils; do ln -s "$ROOT/$p" "$M/$p"; done
"$PY" - "$R/adni" "$W/boxes.npz" <<'EOT'
import sys
from pathlib import Path
import numpy as np
rng, n0 = np.random.default_rng(4), 0
b = Path(sys.argv[1]) / "bank_n4_192"; b.mkdir(); (b / "bank_meta.json").write_text("{}")
for split, n in (("train", 160), ("val", 34), ("test", 34)):
    shared = rng.standard_normal((n, 4, 4, 4), dtype=np.float32).repeat(8, 1).repeat(8, 2).repeat(8, 3)
    for view, sign in (("t1", 1), ("flair", -1)):
        np.save(b / f"{split}_{view}.npy", (sign * shared + 1.2 * rng.standard_normal(shared.shape, dtype=np.float32)).astype(np.float16))
    np.save(b / f"{split}_ids.npy", np.array([f"made{n0 + i:04d}" for i in range(n)])); n0 += n
a, b = np.arange(32) // 4, np.arange(32) // 8
np.savez(sys.argv[2], GEO256=(a[:, None, None] * 32 + a[None, :, None] * 4 + b[None, None, :]).astype(np.int16))
EOT
printf '#!/bin/bash\nexport OMP_NUM_THREADS='$T' MKL_NUM_THREADS='$T' OPENBLAS_NUM_THREADS='$T'\ncase "$1 ${2:-}" in *whole421.py" train"|*stage276/warm.py*) exec %s %s/det301.py "$@" ;; *export276.py*|*export443.py*) export CUDA_VISIBLE_DEVICES= ;; esac\nexec %s "$@"\n' "$PY" "$W/bin" "$PY" > "$W/bin/python"
printf '#!/bin/bash\necho made-up card, 32768 MiB\n' > "$W/bin/nvidia-smi"; chmod +x "$W/bin/"*
cp "$C/stage301/det301.py" "$W/bin/"; export PATH=$W/bin:$PATH
cd "$M" || exit 1
A=$D/adni SHIM=out/regional_pilot_20261028/shim:. O=$D/adni/stage443
export S443_STEPS=1200 S443_EVERY=200 S443_REBUILD=100 S443_BOXFILE=$W/boxes.npz S443_BOXES_SHA=$(sha256sum "$W/boxes.npz" | cut -c1-12)
F="--pool tail --t1key t1 --real --jitter 3 --rotate 3 --patch-weight 0 --contrastive-loss-type infonce --predict-weight 0 --code-batches 100 --code-neighbours 31 --keep-checkpoints --backbone ae --cut-residual --resume --fifth-conv --seed 42"
N=adni_n4_192_codebatch_predict0_ E=20k_j3_aeenc5_scanonly_s42
PYTHONPATH=$D/stage276:$D/stage90:$D:$SHIM python $D/stage276/warm.py $A/bank_n4_192 $A/runs/${N}c512_$E cold 1200 200 $F --content-units 512 > $A/logs/${N}c512_$E.log 2>&1 &
S421_BOXES=$W/boxes.npz PYTHONPATH=$D/stage421:$D/stage415:$D/stage90:$D:$SHIM python $D/stage421/whole421.py train 4 $A/bank_n4_192 $A/runs/${N}small256w4_c512_$E cold 1200 200 $F --content-units 512 > $A/logs/${N}small256w4_c512_$E.log 2>&1
wait; for x in "" small256w4_; do echo "partner $x: $(tail -n 1 $A/logs/${N}${x}c512_$E.log | cut -c1-200)"; done
# (codes are written on the processor: this machine's card rounds convolutions to three digits, which the cluster's V100s do not)
# the 18 saved networks: random weights; codes by stage 276's own export where the real ones exist; the averages of the 512-number network by a plain count over voxels
"$PY" - "$A" "$W" <<'EOT'
import json, os, sys
from pathlib import Path
import numpy as np, torch
A, W = Path(sys.argv[1]), Path(sys.argv[2])
base = A / "runs/adni_n4_192_codebatch_predict0_c512_20k_j3_aeenc5_scanonly_s42"
state, report = torch.load(base / "model_01200.pt", map_location="cpu", weights_only=False), json.loads((base / "report.json").read_text())
torch.manual_seed(1)
for loss in ("aeenc", "aerecon"):
    for c in (64, 128, 256):
        for s in (42, 1, 2):
            d = A / f"runs/adni_n4_192_codebatch_predict0_c{c}_20k_j3_{loss}5_scanonly_s{s}"; d.mkdir()
            model = {k: (torch.randn(c, *v.shape[1:]) * .05 if k.endswith("net.11.weight") else torch.randn(c) * .05 if k.endswith("net.11.bias") else v * (1 + .1 * torch.randn_like(v)) if ".net." in k and v.is_floating_point() else v[tuple(slice(c) if n == 512 else slice(None) for n in v.shape)]) for k, v in state["model"].items()}
            pool = {k: v[:c] if v.dim() and len(v) == 512 else v for k, v in state["pool"].items()}
            torch.save({**state, "model": model, "pool": pool}, d / "model_01200.pt")
            report["args"] |= {"content_units": str(c), "seed": str(s)}; (d / "report.json").write_text(json.dumps(report))
EOT
code() { # RUN OUT: stage 276's own export
    mkdir -p "$W/ckpt/$1_step1200"; cp $A/runs/$1/report.json "$W/ckpt/$1_step1200/"; ln -sfn "$PWD/$A/runs/$1/model_01200.pt" "$W/ckpt/$1_step1200/model.pt"
    PYTHONPATH=$D/stage276:$D/stage90:$D:$SHIM python $D/stage276/export276.py "$2" "$W/ckpt/$1_step1200" > "$W/export.log" 2>&1 || tail -n 2 "$W/export.log"; }
for c in 64 256; do code ${N}c${c}_20k_j3_aeenc5_scanonly_s2 $A/stage313/exports; code ${N}c${c}_20k_j3_aerecon5_scanonly_s2 $A/stage315/exports; done; code ${N}c512_$E "$W/five"; ls $A/stage31[35]/exports "$W/five"
"$PY" - "$A" "$W" <<'EOT'
import sys
from pathlib import Path
import numpy as np, torch
import torch.nn.functional as F
A, W = Path(sys.argv[1]), Path(sys.argv[2])
run = "adni_n4_192_codebatch_predict0_c512_20k_j3_aeenc5_scanonly_s42"
m, boxes = torch.load(A / f"runs/{run}/model_01200.pt", map_location="cpu", weights_only=False)["model"], np.load(W / "boxes.npz")["GEO256"]
d = np.load(W / f"five/{run}_step1200.npz"); out = []
for enc, view in (("encoder", "t1"), ("encoder_v1", "flair")):
    x = torch.from_numpy(np.concatenate([np.load(A / f"bank_n4_192/{s}_{view}.npy") for s in ("train", "val", "test")]).astype(np.float32))[:, None]
    for i in (0, 2, 4):
        x = F.gelu(F.conv3d(x, m[f"{enc}.net.{i}.weight"], m[f"{enc}.net.{i}.bias"], stride=2, padding=1))
    big = x.numpy().repeat(8, 2).repeat(8, 3).repeat(8, 4)
    out.append(np.stack([big[:, :, boxes == b].mean(2) for b in range(256)], 1).reshape(len(big), -1))
np.savez(A / "stage406/ce42.npz", code=np.concatenate([d[f"code_{s}"] for s in ("train", "val", "test")], axis=1), p8=np.stack(out))
EOT
fix() { for f in $(grep -oE 'adni/[A-Za-z0-9_/.]+:[0-9a-f]{12}' "$S/job_first443.sh"); do p=${f%%:*} q=${f%%:*}; q=${q//model_20000/model_01200}; q=${q//step20000/step1200}; sed -i "s#$p:[0-9a-f]*#$q:$(sha256sum $D/$q | cut -c1-12)#; s#$q:[0-9a-f]*#$q:$(sha256sum $D/$q | cut -c1-12)#" $D/stage443/job_first443.sh; done; }
fix
last() { tail -n 1 | cut -c1-330; }
first() { bash $D/stage443/job_first443.sh; }
job() { bash $D/stage443/job_train443.sh "$@"; }
echo "== the first job"; first | cut -c1-500; echo "again: $(first | last)"; ls $O/saved | wc -l
cp $A/stage406/ce42.npz "$W/keep.npz"; "$PY" -c "
import numpy as np; d=dict(np.load('$W/keep.npz')); d['p8'][0,3]+=.1*d['p8'].std(); np.savez('$A/stage406/ce42.npz',**d)"; rm $O/DONE_first; echo "SPOILT averages, checksum: $(first | last)"; fix; echo "SPOILT averages: $(first | last)"; cp "$W/keep.npz" $A/stage406/ce42.npz; fix
echo "== a network with small matches, killed and started again"
RUN=${N}small256w4_c1024_$E
setsid bash $D/stage443/job_train443.sh small 1024 42 > "$W/job.log" 2>&1 & pid=$!
for i in $(seq 18000); do grep -qaE '^step +1050 ' $A/logs/$RUN.log 2> /dev/null && break; kill -0 $pid 2> /dev/null || break; sleep .2; done
kill -9 -- "-$pid"; wait $pid 2> /dev/null; echo "killed at step 1,050 or after; seconds kept: $(cat $O/seconds_small_c1024_s42)"
job small 1024 42 >> "$W/job.log" 2>&1; cut -c1-420 "$W/job.log"; grep -a '^resumed' $A/logs/$RUN.log | cut -c1-120; job small 1024 42 | last
S421_BOXES=$W/boxes.npz PYTHONPATH=$D/stage421:$D/stage415:$D/stage90:$D:$SHIM python $D/stage421/whole421.py train 4 $A/bank_n4_192 "$W/unbroken_small256w4_j3_s42" cold 1200 200 $F --content-units 1024 > "$W/unbroken.log" 2>&1
"$PY" -c "
import torch; a,b=[torch.load(f,map_location='cpu',weights_only=False) for f in ('$A/runs/$RUN/model_01200.pt','$W/unbroken_small256w4_j3_s42/model_01200.pt')]
print('stopped and continued = unbroken:', all(torch.equal(v, b['model'][k]) for k, v in a['model'].items()))"
echo "== one match, 1,024"; job one 1024 42 | cut -c1-420; ls $O/exports $O/layer8
"$PY" -c "
import glob, json, numpy as np
for f in sorted(glob.glob('$O/exports/*.npz')): print(f[-70:], np.load(f)['code_test'].shape)
for f in sorted(glob.glob('$O/layer8/*.npz')): print(np.load(f)['p8'].shape)
c = {k: json.load(open(f'$O/curves/{k}_c1024_s42.json'))['curve'][0]['heldout_loss'] for k in ('one', 'small')}; print('same start in both kinds:', c)"
rm $O/DONE_one_c1024_s42; r=$A/runs/${N}c1024_$E/report.json; sed -i.keep 's/"content_units": "1024"/"content_units": "256"/' $r; echo "SPOILT size: $(job one 1024 42 | last)"; mv $r.keep $r
echo 26690 > $O/seconds_one_c1024_s42; echo "TIME USED UP: $(job one 1024 42 | last)"; echo 0 > $O/seconds_one_c1024_s42
rm $O/repeat_one_s42.json; echo "TOO SLOW for its time: $(S443_LIMIT=930 job one 1024 42 | last)"; echo 0 > $O/seconds_one_c1024_s42
sed -i.keep -E 's/^(step +250 global )[0-9.]+/\19.999/' $A/logs/${N}c512_$E.log; rm -f $O/repeat_one_s42.json $O/DONE_one_c1024_s42; echo "SPOILT partner's loss: $(job one 1024 42 | last)"
echo "SPOILT boxes: $(S443_BOXES_SHA=000000000000 job one 1024 42 | last)"; echo "other size: $(job one 300 42 | last)"; echo x >> $D/stage443/NOTES.md; echo "SPOILT rules: $(job one 1024 42 | last)"; echo "END"
