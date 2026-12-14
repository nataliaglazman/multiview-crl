#!/bin/bash
# Stage 157: waits (every 10 minutes, up to 24 hours) for burden-s157-ae and burden-s157-smoke to log DONE, a failure
# or a traceback. Copies back, each checked on the cluster for anything shaped like an ADNI subject ID, the six
# 20-unit autoencoders' training.json (1 mm and 2 mm, three seeds), smoke.json, and the logs; then prints precondition
# C (each view of seed 42 stopped on patience before the cap, at each resolution) and the smoke's rule. Runs, exports
# and banks stay on the cluster.
set -uo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
S=$D/causal/stage157
HOST=${HOST:-aicheadnode}
R=/nfs/home/nglazman/crl-2/multiview-crl/$D
O=$R/adni/stage157
PY=${PY:-$HOME/miniconda3/envs/monai_env/bin/python}
ONLY=${ONLY:-both}  # as submit_s157b.sh: a job not submitted counts as ended
remote() { ssh -o BatchMode=yes "$HOST" "$@"; }
ended() { # LOG: DONE, or a failure the job reported, or a traceback
    remote "grep -qE ' DONE$|failed|did not finish|holds a subject ID|Traceback' $R/adni/logs/$1 2> /dev/null"
}
mkdir -p "$S/out/logs"
for _ in $(seq 1 144); do
    ae=waiting smoke=waiting
    { [ "$ONLY" = smoke ] || ended stage157b.log; } && ae=ended
    { [ "$ONLY" = ae ] || ended stage157c_smoke.log; } && smoke=ended
    echo "$(date '+%H:%M') autoencoder $ae, smoke $smoke"
    [ "$ae" = ended ] && [ "$smoke" = ended ] && break
    sleep 600
done
fetch() { # REMOTE DEST
    local n
    n=$(remote "if [ -f $1 ]; then grep -c -E '[0-9]{3}_S_[0-9]{3,5}' $1; else echo missing; fi")  # grep -c exits 1 on 0
    if [ "$n" = 0 ]; then scp -q -o BatchMode=yes "$HOST:$1" "$2" && echo "copied ${1#$R/}";
    else echo "not copied (${n} lines shaped like a subject ID, or missing): ${1#$R/}"; fi
}
for edge in 96 192; do
    for seed in 42 1 2; do
        fetch "$O/training_ae${edge}_u20_s$seed.json" "$S/out/"
        fetch "$O/logs/train_ae${edge}_u20_s$seed.log" "$S/out/logs/"
    done
done
fetch "$O/smoke.json" "$S/out/"
for f in smoke_run.log smoke_export.log smoke_gpu.csv; do fetch "$O/logs/$f" "$S/out/logs/"; done
fetch "$R/adni/logs/stage157b.log" "$S/out/logs/"
fetch "$R/adni/logs/stage157c_smoke.log" "$S/out/logs/"
"$PY" - "$S/out" <<'EOF'
import json, sys
from pathlib import Path
out = Path(sys.argv[1])
for edge, seed in [(e, s) for e in (192, 96) for s in (42, 1, 2)]:
    f = out / f"training_ae{edge}_u20_s{seed}.json"
    if not f.exists():
        print(f"{edge} seed {seed}: no training.json")
        continue
    views = json.loads(f.read_text())["views"]
    print(f"{edge} seed {seed}: " + "; ".join(f"{v} best epoch {m['epoch']} of {m['epochs_run']} run, stopped on {m['stopped']}, "
                                       f"validation loss {m['validation_loss']:.4f}" for v, m in views.items()))
    if seed == 42:
        held = all(m["stopped"] == "patience" for m in views.values())
        print(f"precondition C at {edge}:", "holds" if held else "FAILS (step 4 is not read)")
f = out / "smoke.json"
if f.exists():
    s = json.loads(f.read_text())
    print(f"smoke: {s['rule']} (peak {s['peak_gib']} of {s['card_gib']} GiB, {s['card']}, {s['peak_source']});",
          json.dumps(s["described"]))
else:
    print("smoke: no smoke.json")
EOF
