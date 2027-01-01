#!/bin/bash
# Stage 438: the training job script itself on made-up scans in a folder laid out like the cluster's checkout (after stage 424's mock424.sh).
#   bash mock438.sh WORK CODE BANK   (WORK: a new folder; CODE: a copy of the cluster's code; BANK: stage 424's made-up scans)
# The paper-split runs' stand-ins are made by stage 404's and stage 353's own trainers; then all eight runs (one T and one AE are killed after a save and started again), second starts, the hour limit, the refusals.
# One process at a time on the graphics card, at most S438_CAP GB. Nothing is deleted.
set -uo pipefail
cd "$(dirname "$0")/../../../.." || exit 1
ROOT=$PWD D=out/burden_feasibility_20261102 C=$PWD/out/burden_feasibility_20261102/causal PY=/home/ng24/miniconda3/envs/monai_env/bin/python W=$1 CODE=$2 BANK=$3
[ ! -e "$W" ] || { echo "$W exists"; exit 1; }
export PYTHONDONTWRITEBYTECODE=1 PYTHONWARNINGS=ignore S438_CAP=${S438_CAP:-1.4}
M=$W/checkout R=$W/checkout/$D
mkdir -p "$R" "$M/out/regional_pilot_20261028" "$W/bin" "$W/aside"
(cd "$CODE" && tar cf - --exclude=./adni .) | tar xf - -C "$R"; mkdir -p "$R"/{stage438,stage404,stage353}
for f in $(cut -d" " -f1 "$C/stage438/inner438.txt" | grep -v ^adni); do mkdir -p "$R/$(dirname $f)"; cp "$C/$f" "$R/$f"; done
cp "$C"/stage438/{RULES.md,RULES_ADD.md,saved438.txt,check438.py,inner438.py,inner438.txt,job_train438.sh} "$R/stage438/"; cp "$C"/stage404/{whole404.py,warm.py} "$R/stage404/"; cp "$C"/stage353/{whole353.py,warm.py} "$R/stage353/"
ln -sfn "$ROOT/out/regional_pilot_20261028/shim" "$M/out/regional_pilot_20261028/shim"
for p in training models data eval utils; do [ -e "$M/$p" ] || ln -s "$ROOT/$p" "$M/$p"; done
cp "$C/stage438/cap438.py" "$W/bin/"
cd "$M" || exit 1
A=$D/adni O=$D/adni/stage438; mkdir -p "$A"/{runs,logs,stage404/runs}; cp -r "$BANK" "$A/bank_n4_96"
$PY "$C/stage438/world438.py" splits "$BANK" "$A" || exit 1
cat > "$W/bin/python" <<EOT
#!/bin/bash
case "\$1 \${2:-}" in
    *whole353.py" train" | *whole404.py" train" | *export228.py" "*) exec $PY $W/bin/cap438.py "\$@" ;;
    *check438.py" "*) exec $PY $C/stage438/world438.py driver "\$@" ;;
esac
exec $PY "\$@"
EOT
chmod +x "$W/bin/python"
export PATH=$W/bin:$PATH S438_EVERY=50 S438_SAVE=10 S438_REBUILD=20 S438_PAUSE=1 S438_STEPS=100 S438_LONG=100 S438_LOOK=1
SHIM=out/regional_pilot_20261028/shim:.
FLAGS=(--pool tail --t1key t1 --real --rotate 3 --patch-weight 0 --contrastive-loss-type infonce --predict-weight 0 --content-units 512 --keep-checkpoints --backbone ae --cut-residual --jitter 1.5)
T=(--code-batches 20 --code-neighbours 63 --batch-size 64) AE=(--uniform --lr 3e-4 --recon-only)
job() { bash "$D/stage438/job_train438.sh" "$@" 2>&1; }
last() { tail -n 1 | cut -c21-400; }
train() { # STAGE BANK OUT LOG FLAGS: a trainer on its own, without the job
    local s=$1 b=$2 o=$3 l=$4; shift 4
    PYTHONPATH=$D/stage$s:$D/stage301:$D/stage333:$D/stage305:$D/stage90:$D:$SHIM python "$D/stage$s/whole$s.py" train "$b" "$o" cold 100 50 "${FLAGS[@]}" "$@" > "$l" 2>&1; echo "$(basename "$o"): $(grep -a '^DONE' "$l" || tail -n 1 "$l" | cut -c1-300)"
}
echo "== the paper-split runs' stand-ins"
for s in 42 1; do
    r=adni_n4_96_s404_codebatch_b64_predict0_c512_20k_j1p5_aeenc_scanonly_s$s; train 404 "$A/bank_n4_96" "$A/stage404/runs/$r" "$A/logs/$r.log" "${T[@]}" --seed $s --resume-every 10
    r=adni_n4_96_uniform_lr3e4_predict0_c512_40k_j1p5_aerecon_scanonly_s$s; train 353 "$A/bank_n4_96" "$A/runs/$r" "$A/logs/$r.log" "${AE[@]}" --seed $s --resume-every 10
done
$PY - "$A" "$D" <<'END' # the saved list with the stand-ins' checksums
import hashlib, re, sys
from pathlib import Path
A, D = map(Path, sys.argv[1:]); sha = lambda f: hashlib.sha256(Path(f).read_bytes()).hexdigest()[:12]
names = [l.split()[0] for l in (D / "stage438/saved438.txt").read_text().splitlines()]
(D / "stage438/saved438.txt").write_text("".join(f"{f} {sha(A / f) if (A / f).exists() else '000000000000'}\n" for f in names))
import numpy as np
b = np.arange(48) // 6; box = (b[:, None, None] * 8 + b[None, :, None]) * 4 + (np.arange(48) // 12)[None, None]; (A / "stage212").mkdir(); np.savez(A / "stage212/parcels212.npz", GEO256=box)  # 256 boxes of made-up scans of 48 voxels
q = D / "stage438/inner438.txt"; q.write_text(re.sub(r"(adni/stage212/parcels212.npz) \w+", rf"\1 {sha(A / 'stage212/parcels212.npz')}", q.read_text()))
p = D / "stage438/job_train438.sh"; t = p.read_text()
for f in ("saved438.txt", "inner438.txt"): t, n = re.subn(rf"stage438/{f}:\w+", f"stage438/{f}:{sha(D / 'stage438' / f)}", t); assert n == 1
p.write_text(t)
END
run_of() { case $1 in T) echo "$O/runs/adni_n4_96_s438$2_codebatch_b64_predict0_c512_20k_j1p5_aeenc_scanonly_s$3" ;; AE) echo "$O/runs/adni_n4_96_s438$2_uniform_lr3e4_predict0_c512_40k_j1p5_aerecon_scanonly_s$3" ;; esac; }
echo "== wrong words, a stop, another file"
job C a 42 | last; job T c 42 | last; job T a 2 | last; job T a | last; job AE a 42 5 | last
mkdir -p "$O"; touch "$O/STOP"; job T a 42 | last; mv "$O/STOP" "$W/aside/"
f=$A/stage418n2/a/ids.npy; cp "$f" "$W/aside/ids.npy"; echo x >> "$f"; job T a 42 | last; cp "$W/aside/ids.npy" "$f"
echo "== the hour limit"
for w in "T a 42" "AE b 42"; do
    read -r m s n <<< "$w"
    S438_LIMIT=14 job $w > "$W/limit_$m.log"; last < "$W/limit_$m.log"; before=$(ls "$(run_of $m $s $n)" 2> /dev/null | wc -l)
    echo "   saved files in its folder $before; its trainers left: $(pgrep -f "whole404.py train .*$(basename "$(run_of $m $s $n)")" | wc -l); started again: $(S438_LIMIT=14 job $w | last)"
    mkdir -p "$W/aside/limit_$m"; mv "$O" "$W/aside/limit_$m/"
done
echo "== killed after a save, and started again"
killed() {
    local run pid i; run=$(run_of $1 $2 $3)
    setsid bash "$D/stage438/job_train438.sh" "$@" > "$W/$1.log" 2>&1 & pid=$!
    for i in $(seq 6000); do [ -e "$run/model_00050.pt" ] && break; kill -0 $pid 2> /dev/null || break; sleep .1; done
    pkill -9 -s $pid; wait $pid 2> /dev/null; sleep 1
    echo "stopped $*; saves: $(ls "$run/resume.pt" 2> /dev/null | wc -l), its processes left: $(pgrep -s $pid | wc -l), seconds counted: $(cat "$O/seconds_$1_$2_s$3")"
    job "$@" >> "$W/$1.log"; grep -a "trained\|G3\|MiB\|JOB" "$W/$1.log" | grep -v START | cut -c1-400
    echo "resume lines in its log: $(grep -ac '^resumed at step' "$O/logs/$(basename "$run").log")"
}
killed T a 42; killed AE b 42
echo "== the other six"
echo "T a 1, a run whose extra export takes too long: $(S438_INNER=1 job T a 1 | last)"
cp "$A/stage212/parcels212.npz" "$W/aside/"; echo x >> "$A/stage212/parcels212.npz"; echo "AE a 1, another file of boxes: $(job AE a 1 | last)"; cp "$W/aside/parcels212.npz" "$A/stage212/parcels212.npz"
for w in "T b 42" "T b 1" "AE a 42" "AE b 1"; do echo "$w: $(job $w | last)"; done
echo "they count as done: $(ls "$O"/DONE_* | wc -l) of 8; the inner layer: $(ls "$O"/INNER_* | wc -l) saved, $(ls "$O"/NOINNER_* | wc -l) missing"
echo "== the pod stops between the end of a run and its extra export; no time left; an export that fails"
again() { mkdir -p "$W/aside/$2"; mv "$O"/{INNER_$1,NOINNER_$1,inner/$1} "$W/aside/$2/" 2> /dev/null; }
again T_a_s1 stopped; job T a 1 | last
again AE_a_s1 late; cp "$O/seconds_AE_a_s1" "$W/aside/"; echo 10790 > "$O/seconds_AE_a_s1"; job AE a 1 | last; again AE_a_s1 late2; cp "$W/aside/seconds_AE_a_s1" "$O/"
f=$(realpath "$O/exports/AE_a_s1.npz"); cp "$f" "$W/aside/code.npz"; $PY -c "
import sys, numpy as np
d = dict(np.load(sys.argv[1])); d['code_test'] = d['code_test'] + d['code_test'].std(); np.savez(sys.argv[1], **d)" "$f"; job AE a 1 | last; cp "$W/aside/code.npz" "$f"; again AE_a_s1 fails; job AE a 1 | last
state() { (cd "$O" && find runs exports curves inner DONE_* INNER_* -printf '%p %s %T@ %l\n' | sort | sha256sum); }
before=$(state); for m in T AE; do for s in a b; do for n in 42 1; do job $m $s $n | last; done; done; done
[ "$before" = "$(state)" ] && echo "second starts change nothing" || echo "A SECOND START CHANGED SOMETHING"
echo "== the job refuses a run with other settings (G2), and a code with a test person among its training people (G3)"
r=$(run_of T b 1); cp "$r/report.json" "$W/aside/report.json"; mv "$O/DONE_T_b_s1" "$W/aside/"; sed -i 's/"jitter": "1.5"/"jitter": "3.0"/' "$r/report.json"; job T b 1 | last; cp "$W/aside/report.json" "$r/report.json"
e=$(realpath "$O/exports/T_b_s1.npz"); cp "$e" "$W/aside/export.npz"; $PY -c "
import sys, numpy as np
d = dict(np.load(sys.argv[1])); d['ids_train'] = d['ids_train'].copy(); d['ids_train'][0] = d['ids_test'][0]; np.savez(sys.argv[1], **d)" "$e"; job T b 1 | last; [ -e "$O/DONE_T_b_s1" ] && echo "A REFUSED RUN COUNTS AS DONE"
cp "$W/aside/export.npz" "$e"; job T b 1 | last
echo "outside stage438 touched by this stage's jobs: $(ls -d "$A"/runs/*s438* "$A"/logs/*s438* "$A"/stage404/runs/*s438* 2> /dev/null | wc -l)"
echo "== unbroken runs"
train 404 "$A/stage418n2/a/bank_n4_96" "$W/unbroken_T_j1p5_" "$W/unbroken_T.log" "${T[@]}" --seed 42
train 404 "$A/stage418n2/b/bank_n4_96" "$W/unbroken_AE_j1p5_" "$W/unbroken_AE.log" "${AE[@]}" --seed 42
$PY "$C/stage438/check_mock438.py" "$O" "$A" "$W"
