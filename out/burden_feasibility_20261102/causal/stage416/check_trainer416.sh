#!/bin/bash
# Stage 416, gate G1: the trainer copy on made-up scans, with deterministic algorithms. (a) without --init-run and --imix it trains exactly as stage 301's; (b) a run started with --init-run evaluates at its step 0
# exactly as the saved network did at its last evaluation, and differs from a run without it; (c) such a run, killed and started again, ends exactly as an unbroken one, from its own save; (d) --imix stops and
# continues exactly, and trains as stage 392's copy does.   bash check_trainer416.sh WORK gPP   (after world416.sh)
set -uo pipefail
W=$1 G=$2 PY=/home/ng24/miniconda3/envs/monai_env/bin/python; cd "$W/checkout" || exit 1
D=out/burden_feasibility_20261102; A=$D/adni H=$D/stage416 T=$W/trainer; rm -rf "${T:?}"; mkdir -p "$T/aside"
echo 600 > /proc/self/oom_score_adj
export PATH=$(dirname $PY):$PATH OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PYTHONWARNINGS=ignore PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 MALLOC_MMAP_MAX_=0 MALLOC_TRIM_THRESHOLD_=100000000000
NEW=$(sha256sum "$H/trainer/warm.py" | cut -c1-12); echo "trainer copy $NEW, region $G"
FLAGS="--pool tail --t1key t1 --real --jitter 3 --rotate 3 --patch-weight 0 --contrastive-loss-type infonce --predict-weight 0 --content-units 32 --code-batches 10 --code-neighbours 31 --keep-checkpoints --backbone ae --cut-residual --seed 42"
REST=$D/stage90:$D:out/regional_pilot_20261028/shim:.
go() { # NAME TRAINER_FOLDER SHA EXTRA...
    local n=$1 p=$2 s=$3; shift 3
    TRAINER=$s PYTHONPATH=$p:$D/stage301:$REST python $H/det416.py train F16 $G $A/stage330/boxes $A/bank_n4_96 $A/bank_n4_192 "$T/$n/x_F16_${G}_x" cold 30 10 $FLAGS "$@" > "$T/$n.log" 2>&1
    echo "$n: $(tail -n 1 "$T/$n.log" | cut -c1-200)"
}
start=$T/off/x_F16_${G}_x/model_00030.pt
go old $D/stage301 74919e5963e4 & sleep 20; nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader | tr '\n' ';'; echo; wait
go off $H/trainer "$NEW"
go from $H/trainer "$NEW" --init-run "$start"
go mix $H/trainer "$NEW" --imix
go mix392 $D/stage392/trainer 980164f79e62 --imix
export TRAINER=$NEW
again() { # NAME EXTRA...
    local n=$1; shift
    PYTHONPATH=$H/trainer:$D/stage301:$REST PY=python bash $D/stage301/run_resumable.sh "$T/$n.log" "$T/$n/x_F16_${G}_x" "$T/aside" -- python $H/det416.py train F16 $G $A/stage330/boxes $A/bank_n4_96 $A/bank_n4_192 "$T/$n/x_F16_${G}_x" cold 30 10 $FLAGS "$@" --resume-every 7
}
export -f again; export T A H D G FLAGS REST
for n in from2 mix2; do
    [ $n = from2 ] && extra="--init-run $start" || extra=--imix
    mkdir -p "$T/$n"
    setsid bash -c "again $n $extra" > "$T/$n.first" 2>&1 & pid=$!
    for i in $(seq 3600); do [ -e "$T/$n/x_F16_${G}_x/model_00020.pt" ] && break; kill -0 $pid 2> /dev/null || break; sleep .1; done
    kill -9 -- "-$pid"; wait $pid 2> /dev/null; echo "$n killed; $(ls "$T/$n/x_F16_${G}_x" | tr '\n' ' ')"
    again $n $extra; grep -h "^started from\|^resumed\|refused" "$T/$n.log"
done
PYTHONPATH=$H/trainer:$D/stage301:$REST python - "$T" "x_F16_${G}_x" <<'END'
import json, sys, torch
t, n = sys.argv[1:]
state = lambda r, f="model.pt": torch.load(f"{t}/{r}/{n}/{f}", map_location="cpu", weights_only=False)
history = lambda r: json.load(open(f"{t}/{r}/{n}/report.json"))["history"]
def same(a, b):
    if isinstance(a, dict): return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    return torch.equal(a, b) if torch.is_tensor(a) else a == b
files = ("model_00010.pt", "model_00020.pt", "model_00030.pt", "model.pt")
pair = lambda a, b: all(same(state(a, f)[k], state(b, f)[k]) for f in files for k in ("model", "pool", "step"))
log = open(f"{t}/from2.log").read()
first, last, cold = history("from")[0]["heldout"], history("off")[-1]["heldout"], history("off")[0]["heldout"]
says = {
    "(a) without the options as stage 301's trainer, steps 10, 20, 30": pair("old", "off") and history("old") == history("off"),
    "(b) with --init-run, step 0 is the saved network's last evaluation, every number": first == last,
    "(b) and differs from a run without it": first["heldout_loss"] != cold["heldout_loss"] and not pair("off", "from"),
    "(c) --init-run, killed and started again, ends as unbroken": pair("from", "from2"),
    "(c) and went on from its own save": "resumed at step 14 from resume.pt" in log and log.index("resumed at step 14") > log.rindex("started from"),
    "(d) --imix, killed and started again, ends as unbroken": pair("mix", "mix2") and "resumed at step 14 from resume.pt" in open(f"{t}/mix2.log").read(),
    "(d) --imix trains as stage 392's copy, and not as the recipe": pair("mix", "mix392") and not pair("mix", "off"),
}
for k, v in says.items(): print(f"{k}: {v}")
print("held-out loss: cold start", cold["heldout_loss"], "| saved network", last["heldout_loss"], "| started from it", first["heldout_loss"])
print("G1", "PASSES" if all(says.values()) else "FAILS")
END
