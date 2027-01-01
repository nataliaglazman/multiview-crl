#!/bin/bash
# Stage 426, gate G1, on made-up scans with deterministic algorithms: (a) with weight 0 both arms' trainer gives stage 301's trainer's network at steps 0, 10, 20, 30; (b) each arm at weight 4 starts from the same step 0
# and ends elsewhere; (c) each arm, killed after a save and started again, ends as unbroken.   [CUDA_VISIBLE_DEVICES=] bash check_trainer426.sh WORK gPP [PEOPLE A STEP]   (after world426.sh)
set -uo pipefail
W=$1 G=$2 N=${3:-3} PY=/home/ng24/miniconda3/envs/monai_env/bin/python; cd "$W/checkout" || exit 1
D=out/burden_feasibility_20261102; A=$D/adni H=$D/stage426 T=$W/trainer; [ -n "${GO_ON:-}" ] || rm -rf "${T:?}"; mkdir -p "$T/aside"   # GO_ON=1: keep the runs of an earlier start that ended (trainer_first.log)
echo 600 > /proc/self/oom_score_adj
export PATH=$(dirname $PY):$PATH OMP_NUM_THREADS=${THREADS:-4} MKL_NUM_THREADS=${THREADS:-4} OPENBLAS_NUM_THREADS=${THREADS:-4} PYTHONWARNINGS=ignore PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 MALLOC_MMAP_MAX_=0 MALLOC_TRIM_THRESHOLD_=100000000000
sed -i -E "s/--batch-size [0-9]+/--batch-size $N/" "$D/reference/flags.txt"
FLAGS="--pool tail --t1key t1 --real --jitter 3 --rotate 3 --patch-weight 0 --contrastive-loss-type infonce --predict-weight 0 --content-units 32 --code-batches 10 --code-neighbours $((N - 1)) --keep-checkpoints --backbone ae --cut-residual --seed 42"
REST=$D/stage301:$D/stage90:$D:out/regional_pilot_20261028/shim:.
export S426_BOXES=$H/boxes426.npz S426_TASK=$T/task.npz
ended() { [ -n "${GO_ON:-}" ] && grep -qx DONE "$T/$1.log" 2> /dev/null && { say $1; return 0; }; rm -rf "${T:?}/$1" "$T/$1.log"; return 1; }
say() { echo "$(date +%T) $1: $(tail -n 1 "$T/$1.log" | cut -c1-300)"; }
[ -s "$T/task.npz" ] || PYTHONPATH=$H/trainer:$H:$REST python $H/det426.py $H/run426.py task $G $A/stage330/boxes $A/bank_n4_192 $T/task.npz > "$T/task.log" 2>&1; say task
run() { # NAME ARM WEIGHT: the run's folder
    local f; [ $2 = S ] && f=own16w4 || f=fine16w4; echo "$T/$1/x_F16_${G}_${f}$([ $3 = 0 ] && echo _G1)_x"
}
mine() { # NAME ARM WEIGHT EXTRA...
    local n=$1 a=$2 w=$3 r; r=$(run $1 $2 $3); shift 3
    until [ "$(free -g | awk '/^Mem/ {print $7}')" -ge "${ROOM:-0}" ]; do sleep 20; done   # the lab PC is shared: wait for memory
    HEADER=start PY=python S426_WEIGHT=$w PYTHONPATH=$H/trainer:$H:$REST bash $D/stage301/run_resumable.sh "$T/$n.log" "$r" "$T/aside" -- \
        python $H/det426.py $H/run426.py train $a $G $A/stage330/boxes $A/bank_n4_96 $A/bank_n4_192 "$r" cold 30 10 $FLAGS "$@"
}
OLD=$T/old/x_F16_${G}_x
ended old || PYTHONPATH=$REST python $H/det426.py $D/stage330/window330.py train F16 $G $A/stage330/boxes $A/bank_n4_96 $A/bank_n4_192 "$OLD" cold 30 10 $FLAGS > "$T/old.log" 2>&1; say old
export S426_F16=$OLD/report.json
for a in S T; do ended off$a || { mine off$a $a 0; say off$a; }; done
for a in S T; do ended on$a || { mine on$a $a 4 --resume-every 7; say on$a; }; done
export -f mine run; export ROOM=${ROOM:-0} T A H D G FLAGS REST
for a in S T; do
    ended again$a && continue
    mkdir -p "$T/again$a"; r=$(run again$a $a 4)
    setsid bash -c "mine again$a $a 4 --resume-every 7" > /dev/null 2>&1 & pid=$!
    for i in $(seq 36000); do [ -e "$r/model_00020.pt" ] && break; kill -0 $pid 2> /dev/null || break; sleep .1; done
    kill -9 -- "-$pid"; wait $pid 2> /dev/null; mine again$a $a 4 --resume-every 7; say again$a
done
PYTHONPATH=$H/trainer:$H:$REST python - "$T" "$G" <<'END'
import json, sys, torch
t, g = sys.argv[1:]
where = {"old": f"x_F16_{g}_x", **{f"off{a}": f"x_F16_{g}_{n}_G1_x" for a, n in (("S", "own16w4"), ("T", "fine16w4"))}, **{f"{k}{a}": f"x_F16_{g}_{n}_x" for k in ("on", "again") for a, n in (("S", "own16w4"), ("T", "fine16w4"))}}
state = lambda r, f: torch.load(f"{t}/{r}/{where[r]}/{f}", map_location="cpu", weights_only=False)
def history(r, usual=True):
    rows = json.load(open(f"{t}/{r}/{where[r]}/report.json"))["history"]
    return [{"step": x["step"], "heldout": x["heldout"], "global": x["loss"].get("global")} for x in rows] if usual else rows
def far(a, b):
    if isinstance(a, dict): return max([0.] + [far(a[k], b[k]) for k in a]) if a.keys() == b.keys() else float("inf")
    if torch.is_tensor(a): return 0. if a.numel() == 0 else float((a.double() - b.double()).abs().max())
    return 0. if a == b else float("inf")
files = ("model_00010.pt", "model_00020.pt", "model_00030.pt")
gap = lambda a, b, keys=("model", "pool", "step"): max(far(state(a, f)[k], state(b, f)[k]) for f in files for k in keys)
says, first = {}, history("old")[0]["heldout"]
for a in "ST":
    says[f"(a) {a} at weight 0 is stage 301's trainer, steps 10 to 30 and every evaluation from step 0"] = gap("old", "off" + a) == 0 and history("old") == history("off" + a)
    says[f"(b) {a} starts from the same step 0 and ends elsewhere"] = history("on" + a)[0]["heldout"] == first and gap("old", "on" + a) > 0
    log = open(f"{t}/again{a}.log").read()
    says[f"(c) {a}, killed and started again, ends as unbroken"] = gap("on" + a, "again" + a, ("model", "pool", "small", "step")) == 0 and history("on" + a, False) == history("again" + a, False) and "resumed at step" in log
for k, v in says.items(): print(f"{k}: {v}")
print("largest gap at weight 0:", {a: gap("old", "off" + a) for a in "ST"}, "; broken against unbroken:", {a: gap("on" + a, "again" + a, ("model", "pool", "small")) for a in "ST"})
for a in "ST": print(a, "addition's loss by evaluation", [round(x["loss"].get("small", float("nan")), 3) for x in history("on" + a, False)][1:], history("on" + a, False)[-1]["small"])
print("G1", "PASSES" if all(says.values()) else "FAILS")
END
