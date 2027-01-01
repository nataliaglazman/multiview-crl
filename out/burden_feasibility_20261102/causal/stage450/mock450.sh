#!/bin/bash
# Stage 450: the training job and the job on changed scans themselves, on made-up scans in a folder laid out like the cluster's checkout (after stage 438's mock).   bash mock450.sh WORK CODE BANK
set -uo pipefail
cd "$(dirname "$0")/../../../.." || exit 1
ROOT=$PWD D=out/burden_feasibility_20261102 C=$PWD/out/burden_feasibility_20261102/causal PY=/home/ng24/miniconda3/envs/monai_env/bin/python W=$1 CODE=$2 BANK=$3
[ ! -e "$W" ] || { echo "$W exists"; exit 1; }
export PYTHONDONTWRITEBYTECODE=1 PYTHONWARNINGS=ignore OMP_NUM_THREADS=4
M=$W/checkout R=$W/checkout/$D; mkdir -p "$R" "$M/out/regional_pilot_20261028" "$W/bin" "$W/aside"
(cd "$CODE" && tar cf - --exclude=./adni .) | tar xf - -C "$R"
for s in 404 353 420 384; do mkdir -p "$R/stage$s"; done; mkdir -p "$R/stage450"
cp "$C"/stage404/{whole404.py,warm.py} "$R/stage404/"; cp "$C"/stage353/{whole353.py,warm.py} "$R/stage353/"; cp "$C/stage420/style420.py" "$R/stage420/"; cp "$C/stage384/export384.py" "$R/stage384/"
cp "$C"/stage450/{RULES.md,saved450.txt,warm.py,whole450.py,check450.py,style450.py,job_train450.sh,job_style450.sh} "$R/stage450/"
ln -sfn "$ROOT/out/regional_pilot_20261028/shim" "$M/out/regional_pilot_20261028/shim"
for p in training models data eval utils; do [ -e "$M/$p" ] || ln -s "$ROOT/$p" "$M/$p"; done
cd "$M" || exit 1
A=$D/adni O=$D/adni/stage450; mkdir -p "$A"/{runs,logs,stage404/runs,stage404/exports,stage353/exports,stage384}; cp -r "$BANK" "$A/bank_n4_96"
printf '#!/bin/bash\ncase "$1" in */check450.py | */style450.py) exec %s %s/stage450/world450.py "$@" ;; esac\nexec %s "$@"\n' "$PY" "$C" "$PY" > "$W/bin/python"; chmod +x "$W/bin/python"
export PATH=$W/bin:$PATH S450_STEPS=100 S450_EVERY=50 S450_SAVE=10 S450_REBUILD=20 S450_PAUSE=1 S450_LOOK=1 S420_EDGE=48
SHIM=out/regional_pilot_20261028/shim:.
FLAGS=(--pool tail --t1key t1 --real --rotate 3 --patch-weight 0 --contrastive-loss-type infonce --predict-weight 0 --content-units 512 --keep-checkpoints --backbone ae --cut-residual --jitter 1.5)
train() { # STAGE OUT FLAGS
    local s=$1 o=$2; shift 2
    PYTHONPATH=$D/stage$s:$D/stage333:$D/stage305:$D/stage90:$D:$SHIM python "$D/stage$s/whole$s.py" train "$A/bank_n4_96" "$o" cold 100 50 "${FLAGS[@]}" "$@" > "$W/$(basename "$o").log" 2>&1; echo "$(basename "$o"): $(tail -n 1 "$W/$(basename "$o").log" | cut -c1-200)"
}
export_of() { # RUN TO
    local n; n=$(basename "$1"); mkdir -p "$W/ckpt/$n"; cp "$1/report.json" "$W/ckpt/$n/"; ln -sfn "$(realpath "$1")/model_00100.pt" "$W/ckpt/$n/model.pt"; mkdir -p "$W/exp"
    PYTHONPATH=$D/stage228:$D/stage90:$D:$SHIM python "$D/stage228/export228.py" "$W/exp" "$W/ckpt/$n" > "$W/exp_$n.log" 2>&1; cp "$W/exp/$n.npz" "$2" || tail -n 2 "$W/exp_$n.log"
}
echo "== stand-ins for T and AE"
for s in 42 1 2; do
    r=$A/stage404/runs/adni_n4_96_s404_codebatch_b64_predict0_c512_20k_j1p5_aeenc_scanonly_s$s; train 404 "$r" --code-batches 20 --code-neighbours 63 --batch-size 64 --seed $s --resume-every 10; export_of "$r" "$A/stage404/exports/final_s${s}_20000.npz"
    r=$A/runs/adni_n4_96_uniform_lr3e4_predict0_c512_40k_j1p5_aerecon_scanonly_s$s; train 353 "$r" --uniform --lr 3e-4 --recon-only --seed $s --resume-every 10; export_of "$r" "$A/stage353/exports/final_s${s}_40000.npz"
done
$PY - "$A" "$D" <<'END'
import hashlib, re, sys, numpy as np
from pathlib import Path
A, D = map(Path, sys.argv[1:]); sha = lambda f: hashlib.sha256(Path(f).read_bytes()).hexdigest()[:12]
np.save(A / "stage384/ids.npy", np.concatenate([np.load(A / f"bank_n4_96/{s}_ids.npy", allow_pickle=True).astype(str) for s in ("train", "val", "test")]))
q = D / "stage450/saved450.txt"; names = [l.split()[0] for l in q.read_text().splitlines()]; q.write_text("".join(f"{f} {sha(A / f)}\n" for f in names))
for f, key, to in (("job_train450.sh", "stage450/saved450.txt", q), ("job_style450.sh", "adni/stage384/ids.npy", A / "stage384/ids.npy")):
    p = D / "stage450" / f; t, n = re.subn(re.escape(key) + r":\w{12}", f"{key}:{sha(to)}", p.read_text()); assert n == 1; p.write_text(t)
END
job() { bash "$D/stage450/job_train450.sh" "$@" 2>&1; }; last() { tail -n 1 | cut -c21-420; }; style() { bash "$D/stage450/job_style450.sh" 2>&1; }
RUN=$O/runs/adni_n4_96_s450_head128_codebatch_b64_predict0_c512_20k_j1p5_aeenc_scanonly_s
echo "== refusals"; job 3 | last; job | last; mkdir -p "$O"; touch "$O/STOP"; job 42 | last; mv "$O/STOP" "$W/aside/"; style | last
echo "== the hour limit"; S450_LIMIT=9 job 1 | last; mv "$O" "$W/aside/limit"
echo "== killed after a save, and started again"
setsid bash "$D/stage450/job_train450.sh" 42 > "$W/H.log" 2>&1 & pid=$!
for i in $(seq 6000); do [ -e "${RUN}42/model_00050.pt" ] && break; kill -0 $pid 2> /dev/null || break; sleep .1; done
pkill -9 -s $pid; wait $pid 2> /dev/null; sleep 1; echo "saves: $(ls "${RUN}42/resume.pt" 2> /dev/null | wc -l)"
job 42 | cut -c1-500; echo "resume lines: $(grep -ac '^resumed at step' "$O"/logs/*_s42.log)"
job 1 | tail -n 3 | cut -c1-500; job 2 | last; job 2 | last
echo "== an unbroken run"
cp -r "${RUN}42" "$W/aside/broken"; PYTHONPATH=$D/stage450:$D/stage333:$D/stage305:$D/stage90:$D:$SHIM python "$D/stage450/whole450.py" train "$A/bank_n4_96" "$W/unbroken_j1p5_" cold 100 50 "${FLAGS[@]}" --code-batches 20 --code-neighbours 63 --batch-size 64 --projector 512 --match-head 128 --seed 42 > "$W/unbroken.log" 2>&1
$PY - "$W/unbroken_j1p5_/model_00100.pt" "${RUN}42/model_00100.pt" <<'END'
import sys, torch
a, b = (torch.load(f, map_location="cpu", weights_only=False) for f in sys.argv[1:])
print("stopped and continued against unbroken, largest gap:", max(float((a[p][k].double() - b[p][k].double()).abs().max()) for p in ("model", "pool") for k in a[p] if a[p][k].numel()), "; head:", max(float((v.double() - b["projector"]["head"][k].double()).abs().max()) for k, v in a["projector"]["head"].items()))
END
echo "== G2 as written, and what it refuses"
for w in "asis" "s/\"jitter\": \"1.5\"/\"jitter\": \"3.0\"/" "s/\"match_head\": \"128\"/\"match_head\": \"64\"/"; do
    [ "$w" = asis ] && cp "${RUN}42/report.json" "$W/x.json" || sed "$w" "${RUN}42/report.json" > "$W/x.json"
    echo "$w: $($PY "$D/stage450/check450.py" run "$W/x.json" "$O"/logs/adni_*_s42.log "$A/stage404/runs/adni_n4_96_s404_codebatch_b64_predict0_c512_20k_j1p5_aeenc_scanonly_s42/report.json" 42 100 50 "$W/y.json" 2>&1 | tail -n 1 | cut -c1-260)"
done
echo "== the job on changed scans"
style | tail -n 2; cat "$O/style_report.json" | tr -d '\n' | cut -c1-600; echo; style | last
$PY - "$O" <<'END'
import sys, numpy as np
for k in ("H0", "T0", "AE0"):
    d = np.load(f"{sys.argv[1]}/style/{k}.npz"); print(k, {c: d[c].shape for c in d}, "curve moves it:", float(np.abs(d["curve"] - d["clean"]).mean()) > 0)
END
mv "$O/logs/style.log" "$W/aside/"; cp "$(realpath "$O/exports/H_s1.npz")" "$W/aside/h1.npz"; $PY -c "
import sys, numpy as np
d = dict(np.load(sys.argv[1])); d['code_test'] = d['code_test'] + .1 * d['code_test'].std(); np.savez(sys.argv[1], **d)" "$(realpath "$O/exports/H_s1.npz")"; echo "a code that is not the network's: $(style | last)"
echo MOCK 450 ENDED
