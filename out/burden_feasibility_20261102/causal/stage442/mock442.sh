#!/bin/bash
# Stage 442: the training job script itself on made-up scans in a folder laid out like the cluster's checkout.   bash mock442.sh WORK   (WORK: a new folder on /data)
set -uo pipefail
cd "$(dirname "$0")/../../../.." || exit 1
ROOT=$PWD D=out/burden_feasibility_20261102 C=$PWD/out/burden_feasibility_20261102/causal PY=/home/ng24/miniconda3/envs/monai_env/bin/python W=$1 CODE=/data/natalia/stage442/code
[ ! -e "$W" ] || { echo "$W exists"; exit 1; }
export PYTHONDONTWRITEBYTECODE=1 PYTHONWARNINGS=ignore S438_CAP=${CAP:-1.8} TMPDIR=/data/natalia/stage442/tmp
M=$W/checkout R=$W/checkout/$D
mkdir -p "$R/stage442" "$M/out/regional_pilot_20261028" "$W/bin" "$W/aside"; cp -r "$CODE"/. "$R/"
cp "$C"/stage442/{RULES.md,check442run.py,whole442.py,warm.py,move442.py,disturb442.py,saved442.txt,job_train442.sh} "$R/stage442/"; cp "$C/stage438/cap438.py" "$W/bin/"
ln -sfn "$ROOT/out/regional_pilot_20261028/shim" "$M/out/regional_pilot_20261028/shim"
for p in training models data eval utils; do ln -s "$ROOT/$p" "$M/$p"; done
cd "$M" || exit 1
A=$D/adni O=$D/adni/stage442; mkdir -p "$A"/{runs,logs,stage404/runs} "$O"
$PY "$C/stage353/world353.py" bank "$A/bank_n4_96"
printf '#!/bin/bash\ncase "$1" in *whole442.py | *whole404.py | *export228.py) exec %s %s/bin/cap438.py "$@" ;; esac\nexec %s "$@"\n' "$PY" "$W" "$PY" > "$W/bin/python"; chmod +x "$W/bin/python"
export PATH=$W/bin:$PATH S442_SAVE=10 S442_REBUILD=20 S442_PAUSE=1 S442_STEPS=100 S442_LONG=100 S442_EVERY=50 S442_LOOK=1 S442_FILE=model_00100.pt
SHIM=out/regional_pilot_20261028/shim:.
FLAGS=(--pool tail --t1key t1 --real --rotate 3 --patch-weight 0 --contrastive-loss-type infonce --predict-weight 0 --content-units 512 --keep-checkpoints --backbone ae --cut-residual --jitter 1.5)
job() { bash "$D/stage442/job_train442.sh" "$@" 2>&1; }
last() { tail -n 1 | cut -c21-420; }
echo "== stand-ins for the saved networks"
for s in 42 1; do
    for k in T AE; do
        if [ $k = T ]; then o=$A/stage404/runs/adni_n4_96_s404_codebatch_b64_predict0_c512_20k_j1p5_aeenc_scanonly_s$s; X=(--code-batches 20 --code-neighbours 63 --batch-size 64); else o=$A/runs/adni_n4_96_uniform_lr3e4_predict0_c512_40k_j1p5_aerecon_scanonly_s$s; X=(--uniform --lr 3e-4 --recon-only); fi
        PYTHONPATH=$D/stage404:$D/stage333:$D/stage305:$D/stage90:$D:$SHIM python "$D/stage404/whole404.py" train "$A/bank_n4_96" "$o" cold 100 50 "${FLAGS[@]}" "${X[@]}" --seed $s --resume-every 10 > "$W/$k$s.log" 2>&1; echo "$k $s: $(grep -a ^DONE "$W/$k$s.log" || tail -n 2 "$W/$k$s.log")"
    done
done
$PY - "$A" "$D" <<'END'
import hashlib, re, sys, numpy as np
from pathlib import Path
A, D = map(Path, sys.argv[1:]); sha = lambda f: hashlib.sha256(Path(f).read_bytes()).hexdigest()
out = {"names": np.array(["one", "two"])}
for s in ("train", "val"):
    ids = np.load(A / f"bank_n4_96/{s}_ids.npy").astype(str); out[s] = np.arange(len(ids)) % 2; out["ids_sha_" + s] = hashlib.sha256("\n".join(ids).encode()).hexdigest()
np.savez(A / "stage442/scanner_groups.npz", **out)
files = [*A.glob("stage404/runs/*/model_00100.pt"), *A.glob("runs/*/model_00100.pt"), *A.glob("stage404/runs/*/report.json"), *A.glob("runs/*/report.json"), A / "bank_n4_96/train_ids.npy", A / "bank_n4_96/val_ids.npy", A / "stage442/scanner_groups.npz"]
(D / "stage442/saved442.txt").write_text("".join(f"{f.relative_to(A)} {sha(f)[:12]}\n" for f in files))
p = D / "stage442/job_train442.sh"; t, n = re.subn(r"stage442/saved442.txt:\w+", "stage442/saved442.txt:" + sha(D / "stage442/saved442.txt")[:12], p.read_text()); assert n == 1; p.write_text(t)
END
echo "== refusals"
job XX 42 | last; job CF 3 | last; job CF | last; touch "$O/STOP"; job CF 42 | last; mv "$O/STOP" "$W/aside/"
cp "$O/scanner_groups.npz" "$W/aside/"; echo x >> "$O/scanner_groups.npz"; job CS 42 | last; cp "$W/aside/scanner_groups.npz" "$O/"
job CF 2 | last
S442_LIMIT=12 job AF 1 | last; S442_LIMIT=12 job AF 1 | last; mkdir -p "$W/aside/limit"; mv "$O"/{runs,logs,seconds_AF_s1} "$W/aside/limit/"
echo "== killed after a save and started again"
for w in "CF 42" "AF 42" "CS 42"; do
    read -r a s <<< "$w"
    setsid bash "$D/stage442/job_train442.sh" $w > "$W/$a.log" 2>&1 & pid=$!
    for i in $(seq 3000); do ls "$O"/runs/*s442${a,,}_*_s$s/model_00050.pt > /dev/null 2>&1 && break; kill -0 $pid 2> /dev/null || break; sleep .1; done
    pkill -9 -s $pid; wait $pid 2> /dev/null; sleep 1
    job $w >> "$W/$a.log"; grep -a "trained\|JOB" "$W/$a.log" | cut -c21-460; echo "   resumed: $(cat "$O"/logs/*s442${a,,}_*_s$s.log | grep -ac '^resumed at step')"
done
echo "== the others"
for w in "CF 1" "AF 1" "AP 1" "CS 1"; do job $w | last; done
state() { (cd "$O" && find runs exports curves DONE_* -printf '%p %s %T@ %l\n' | sort | sha256sum); }
before=$(state); for w in "CF 42" "AF 1"; do job $w | last; done; [ "$before" = "$(state)" ] && echo "second starts change nothing" || echo "A SECOND START CHANGED SOMETHING"
echo "== unbroken twins"
for a in CF AF CS; do
    if [ $a = AF ]; then X=(--uniform --lr 3e-4 --recon-only --move --look strong --same-code auto); src=$A/runs/*aerecon_scanonly_s42/model_00100.pt; else X=(--code-batches 20 --code-neighbours 63 --batch-size 64); src=$A/stage404/runs/*_s42/model_00100.pt; [ $a = CF ] && X+=(--move --look strong) || X+=(--scanner-batches "$O/scanner_groups.npz"); fi
    PYTHONPATH=$D/stage442:$D/stage333:$D/stage305:$D/stage90:$D:$SHIM python "$D/stage442/whole442.py" train "$A/bank_n4_96" "$W/twin_${a}_j1p5_" cold 100 50 "${FLAGS[@]}" "${X[@]}" --seed 42 --continue-from $(echo $src) > "$W/twin_$a.log" 2>&1
    $PY - "$W/twin_${a}_j1p5_/model_00100.pt" "$O"/runs/*s442${a,,}_*_s42/model_00100.pt <<'END'
import sys, torch
a, b = (torch.load(f, map_location="cpu", weights_only=False) for f in sys.argv[1:])
g = max(float((a[p][k].double() - b[p][k].double()).abs().max()) for p in ("model", "pool") for k in a[p] if a[p][k].numel())
print("   the stopped run against an unbroken one, largest difference in a weight:", g, "SAME" if g == 0 else "DIFFERENT")
END
done
echo "done: $(ls "$O"/DONE_* | wc -l) of 7"; echo MOCK DONE
