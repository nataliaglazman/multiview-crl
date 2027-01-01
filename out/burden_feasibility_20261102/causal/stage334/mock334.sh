#!/bin/bash
# Stage 334's scripts on made-up scans and codes, in a folder laid out like the cluster's checkout.
#   ADNI_WIDTH=<folder with the cluster's adni_width.py> bash mock334.sh train WORK H|Z    job_train.sh: S trained first by stage 333's
#            wrapper; the job killed once the new run has a save (a pod moved by Run:ai), started again, and a third time. All under
#            deterministic algorithms, so that equal means equal in every bit
#   bash mock334.sh score WORK LOOK.json       job_score.sh, killed while it reads, started again; its report must equal the in-process
#            one (test_score334.py whole LOOK.json)
#   bash mock334.sh wait WORK LOOK.json        wait334.sh with ssh and runai replaced by local ones
set -uo pipefail
cd "$(dirname "$0")/../../../.." || exit 1
ROOT=$PWD D=out/burden_feasibility_20261102 C=$PWD/out/burden_feasibility_20261102/causal PY=/home/ng24/miniconda3/envs/monai_env/bin/python
WHAT=$1 W=$2; shift 2
[ ! -e "$W" ] || { echo "$W exists"; exit 1; }
echo 600 > /proc/self/oom_score_adj
export PYTHONDONTWRITEBYTECODE=1
M=$W/checkout; R=$M/$D; mkdir -p "$R"/{stage333,stage334,adni/logs} "$W/bin"
if [ "$WHAT" = train ]; then
    ARM=$1; case $ARM in H) SHIFT=0.75 NAME=j0p75 OTHER=0 ;; Z) SHIFT=0 NAME=j0 OTHER=0.75 ;; *) exit 1 ;; esac
    mkdir -p "$R"/{stage305,stage301,stage228,stage90,adni/runs} "$M/out/regional_pilot_20261028"
    cp "$C"/stage334/{whole334.py,job_train.sh} "$R/stage334/"; cp "$C/stage333/whole333.py" "$R/stage333/"; cp "$C/stage305/region305.py" "$R/stage305/"
    cp "$C"/stage301/{warm.py,run_resumable.sh,resume301.py} "$R/stage301/"; cp "$C"/stage228/{warm.py,export228.py} "$R/stage228/"
    cp "$ADNI_WIDTH/adni_width.py" "$R/stage90/"; cp $D/*.py "$R/"; rm -f "$R/adni_width.py"; cp -r $D/reference "$R/reference"
    ln -s "$ROOT/out/regional_pilot_20261028/shim" "$M/out/regional_pilot_20261028/shim"
    for p in training models data eval utils; do ln -s "$ROOT/$p" "$M/$p"; done
    "$PY" - "$W/bank_n4_96" <<'EOS'
import json, sys
from pathlib import Path
import numpy as np
root, rng = Path(sys.argv[1]), np.random.default_rng(334)  # smooth anatomy shared by both scans, noise of its own; 48 voxels wide
root.mkdir(parents=True); (root / "bank_meta.json").write_text(json.dumps({"made": "mock334.sh"}))
number = 0
for split, n in (("train", 72), ("val", 34), ("test", 34)):
    shared = rng.standard_normal((n, 6, 6, 6), dtype=np.float32).repeat(8, 1).repeat(8, 2).repeat(8, 3)
    for view, sign in (("t1", 1), ("flair", -1)):
        np.save(root / f"{split}_{view}.npy", (sign * shared + 0.4 * rng.standard_normal(shared.shape, dtype=np.float32)).astype(np.float16))
    np.save(root / f"{split}_ids.npy", np.array([f"made{number + i:04d}" for i in range(n)])); number += n
EOS
    # python as the job calls it, but a training runs under deterministic algorithms (stage 301's launcher)
    printf '#!/bin/bash\ncase "$1 ${2:-}" in *whole334.py" train") exec %s %s/stage301/det301.py "$@" ;; esac\nexec %s "$@"\n' "$PY" "$C" "$PY" > "$W/bin/python"
    chmod +x "$W/bin/python"
    export PATH=$W/bin:$PATH S334_BANK=$W/bank_n4_96 S334_STEPS=500 S334_EVERY=100 S334_SAVE=50 S334_REBUILD=100 S334_PAUSE=1
    export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONWARNINGS=ignore
    cd "$M" || exit 1
    A=$D/adni O=$D/adni/stage334 E=codebatch_predict0_c512_20k SHIM=out/regional_pilot_20261028/shim:.
    OLD=adni_n4_96_${E}_j1p5_aeenc_scanonly_s42 NEW=adni_n4_96_${E}_${NAME}_aeenc_scanonly_s42
    FLAGS=(--pool tail --t1key t1 --real --rotate 3 --patch-weight 0 --contrastive-loss-type infonce --predict-weight 0 --content-units 512 --code-batches 100
        --code-neighbours 31 --keep-checkpoints --backbone ae --cut-residual --seed 42)
    PYTHONPATH=$D/stage301:$D/stage305:$D/stage90:$D:$SHIM "$PY" "$C/stage301/det301.py" "$D/stage333/whole333.py" train "$W/bank_n4_96" "$A/runs/$OLD" cold 500 500 "${FLAGS[@]}" --jitter 1.5 > "$A/logs/$OLD.log" 2>&1
    echo "S by stage 333's wrapper: $(tail -n 1 "$A/logs/$OLD.log" | cut -c1-120)"
    setsid bash "$D/stage334/job_train.sh" $ARM 42 >> "$W/job.log" 2>&1 & pid=$!
    for i in $(seq 3000); do [ -e "$A/runs/$NEW/model_00200.pt" ] && break; kill -0 $pid 2> /dev/null || break; sleep .1; done
    kill -9 -- "-$pid"; wait $pid 2> /dev/null
    echo "stopped the job; saves: $(ls "$A"/runs/*/resume.pt 2> /dev/null | wc -l); done marks: $(ls "$O"/DONE_* 2> /dev/null | wc -l)"
    bash "$D/stage334/job_train.sh" $ARM 42 >> "$W/job.log" 2>&1
    cut -c1-620 "$W/job.log"
    echo "resume lines $(grep -c '^resumed at step' "$A/logs/$NEW.log"); $(head -1 "$A/logs/$NEW.log" | grep -oE -- '--(jitter|rotate|resume-every) [0-9.]+' | tr '\n' ' ')"
    before=$(ls -l --time-style=full-iso "$O/exports" | sha256sum); bash "$D/stage334/job_train.sh" $ARM 42 | tail -n 1 | cut -c21-
    [ "$before" = "$(ls -l --time-style=full-iso "$O/exports" | sha256sum)" ] && echo "a third start changes nothing"
    # the new run unbroken, with the trainer's own loader and no wrapper
    PYTHONPATH=$D/stage301:$D/stage90:$D:$SHIM "$PY" "$C/stage301/det301.py" "$D/stage301/warm.py" "$W/bank_n4_96" "$W/unbroken" cold 500 100 "${FLAGS[@]}" --jitter $SHIFT > "$W/unbroken.log" 2>&1
    # a run whose report names other shifts is refused, and so is another arm or seed
    rm "$O/DONE_${ARM}_s42"; cp "$A/runs/$NEW/report.json" "$W/report.json"; sed -i -E "s/\"jitter\": \"?[0-9.]+\"?/\"jitter\": \"$OTHER\"/" "$A/runs/$NEW/report.json"
    bash "$D/stage334/job_train.sh" $ARM 42 | tail -n 1 | cut -c21-140; [ ! -e "$O/DONE_${ARM}_s42" ] && echo "refused"; cp "$W/report.json" "$A/runs/$NEW/report.json"
    for x in "S 42" "$ARM 3"; do bash "$D/stage334/job_train.sh" $x | tail -n 1 | cut -c21-; done
    "$PY" - "$O" "$A" "$W" "$OLD" "$NEW" $ARM <<'EOS'
import glob, json, sys
import numpy as np, torch
o, a, w, old, new, arm = sys.argv[1:]
bad = []
def same(x, y):
    x, y = (torch.load(f, map_location="cpu", weights_only=False) for f in (x, y))
    def walk(p, q):
        if isinstance(p, dict): return p.keys() == q.keys() and all(walk(p[k], q[k]) for k in p)
        if isinstance(p, (list, tuple)): return len(p) == len(q) and all(map(walk, p, q))
        return torch.equal(p, q) if torch.is_tensor(p) else np.array_equal(p, q) if isinstance(p, np.ndarray) else True
    return walk(x, y)
r = json.load(open(f"{o}/repeat_{arm}_s42.json"))
if any(x != y for x, y, _ in r["losses"].values()): bad.append(f"the repeat's losses differ from S's: {r['losses']}")
if r["start"]["S"] != r["start"]["new"]: bad.append(f"before training: {r['start']}")
if not same(f"{a}/runs/{old}/model_00500.pt", f"{o}/repeat/{arm}_{old.replace('_20k_', '_500_')}/model_00500.pt"): bad.append("the repeat's weights differ from S's")
if not same(f"{a}/runs/{new}/model_00500.pt", f"{w}/unbroken/model_00500.pt"): bad.append("the new run, stopped and continued, differs from an unbroken one with the trainer's own loader")
if same(f"{a}/runs/{new}/model_00500.pt", f"{a}/runs/{old}/model_00500.pt"): bad.append("the new run's weights are S's")
far = [k for k, (x, _, z) in r["losses"].items() if abs(x - z) > max(.005, .02 * x)]
print("steps at which the new run's loss is not S's:", ", ".join(far) or "none")
if not far: bad.append("gate P would call these shifts unchanged")
c = json.load(open(f"{o}/curves/{arm}_s42.json")); codes = {}
for k in sorted({c["stop"], 500}):
    d = np.load(f"{o}/exports/{new}_step{k:05d}.npz"); m = json.loads(str(d["meta"])); codes[k] = d["code_val"]
    if (m["step"], m["run"]) != (k, f"{new}_step{k:05d}") or d["code_train"].shape != (2, 72, 512) or d["code_test"].shape != (2, 34, 512) or not m["bank"].endswith("bank_n4_96"): bad.append((k, m))
if len(glob.glob(f"{o}/exports/*.npz")) != len(codes) or c["arm"] != arm: bad.append("another number of exports, or another arm")
print(arm, "stops at", c["stop"], "losses", [round(x["heldout_loss"], 3) for x in c["curve"]], "training loss", c["training_loss"])
print("MOCK TRAIN", arm, "FAILS " + str(bad) if bad else "PASSES")
EOS
elif [ "$WHAT" = score ]; then
    for x in training models data eval utils; do ln -s "$ROOT/$x" "$M/$x"; done
    ln -s "$ROOT/out/regional_pilot_20261028" "$M/out/"
    for f in "$ROOT/$D"/*.py; do ln -s "$f" "$R/"; done
    rmdir "$R/stage333"
    for s in 90 187 222 251 260 281 288 305 317 330 333; do ln -s "$C/stage$s" "$R/stage$s"; done
    rmdir "$R/adni/logs" "$R/adni"; "$PY" "$C/stage334/test_score334.py" world "$R" || exit 1
    cp "$C/stage334/score334.py" "$R/stage334/"; mkdir -p "$R/adni/logs"
    sed -e 's/^threads 16$/threads 3/' -e 's/^threads 4$/threads 1/' "$C/stage334/job_score.sh" > "$R/stage334/job_score.sh"
    printf '#!/bin/bash\ncase "$1" in -c) exec %s "$@" ;; esac\nexec %s %s/test_score334.py driver "$@"\n' "$PY" "$PY" "$C/stage334" > "$W/bin/python"
    chmod +x "$W/bin/python"; export PATH=$W/bin:$PATH; O=$R/adni/stage334 LOG=$R/adni/logs/stage334_score.log
    # stage 333's reads of this world, as its job left them; one of them is spoiled: another code's
    export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONWARNINGS=ignore
    for i in 0 1 2; do PYTHONPATH=$ROOT/$D:$ROOT/out/regional_pilot_20261028/shim:$ROOT python "$C/stage333/score333.py" read "$R/adni" --part $i/3 > "$W/read333_$i.log" 2>&1 & done; wait
    echo "stage 333's reads: $(ls "$R"/adni/stage333/parts/*.pkl | wc -l)"; cp "$R/adni/stage333/parts/C512_s1.pkl" "$R/adni/stage333/parts/C512_s2.pkl"
    setsid bash "$R/stage334/job_score.sh" >> "$LOG" 2>&1 & pid=$!
    while [ "$(find "$O/parts" -name '*.pkl' -newer "$W/read333_0.log" 2> /dev/null | wc -l)" -lt 20 ]; do sleep 0.1; kill -0 $pid 2> /dev/null || { echo "ended early"; tail -n 3 "$LOG"; exit 1; }; done
    kill -9 -- "-$pid"; wait $pid 2> /dev/null; echo "killed with $(find "$O/parts" -name '*.pkl' | wc -l) of 31 reads there"
    bash "$R/stage334/job_score.sh" >> "$LOG" 2>&1
    grep -h 'reads done' "$LOG" | tail -n 1 | cut -c21-; tail -n 1 "$LOG" | cut -c21-
    tail -n 1 "$LOG" | grep -q 'JOB DONE scoring' && "$PY" "$C/stage334/test_score334.py" same "$1" "$O/score.json" || exit 1
    echo "a note on 012_S_3456" >> "$O/logs/more.log"; sed 's/^python "\$S" score.*$/true \\/; s/^for i in 0 1 2 3; do python.*$/true/' "$R/stage334/job_score.sh" > "$R/stage334/job_look.sh"
    bash "$R/stage334/job_look.sh" >> "$LOG" 2>&1; tail -n 1 "$LOG" | cut -c21-
    tail -n 1 "$LOG" | grep -q 'holds a subject ID' || exit 1
    sed -i 's/^DROP/ DROP/' "$R/stage334/score334.py"; bash "$R/stage334/job_score.sh" >> "$LOG" 2>&1; tail -n 1 "$LOG" | cut -c21-
    tail -n 1 "$LOG" | grep -q 'score334.py is not' && echo "MOCK SCORE PASSES"
else
    H=$W/pc/stage334; mkdir -p "$H"; ln -s "$C/stage305" "$C/stage317" "$C/stage330" "$C/stage333" "$W/pc/"; cp "$C/stage334/score334.py" "$H/"; cp "$1" "$W/score.json"
    printf '#!/bin/bash\nexec bash -c "${!#}"\n' > "$W/bin/ssh"
    cat > "$W/bin/runai" <<'EOS'
#!/bin/bash
# training standard submit NAME ... bash -c "cd REPO && bash D/stage334/SCRIPT ARGS >> LOG 2>&1"
name=$4 cmd=${!#} W=$(cd "$(dirname "$0")/.." && pwd)
if [ "$name" = burden-s334-z-s42 ] && [ ! -e "$W/refused" ]; then touch "$W/refused"; echo "error: the server is busy"; exit 1; fi
echo "$name" >> "$W/calls.txt"
log=$(sed 's/.*>> \([^ ]*\) .*/\1/' <<< "$cmd") args=$(sed 's/.*stage334\/\([^>]*\) >>.*/\1/' <<< "$cmd")
cd "$(sed 's/^cd \([^ ]*\) .*/\1/' <<< "$cmd")" || exit 1
A=out/burden_feasibility_20261102/adni O=out/burden_feasibility_20261102/adni/stage334
mkdir -p $O/{logs,curves}
set -- $args
if [ "$1" = job_train.sh ]; then
    k=$2_s$3; [ $2 = H ] && j=j0p75 || j=j0
    n=adni_n4_96_codebatch_predict0_c512_20k_${j}_aeenc_scanonly_s$3
    printf 'step     0 eval\nstep 20000 global 0.1\nDONE\n' > "$A/logs/$n.log"; [ $k = Z_s2 ] && echo "a note on 012_S_3456" >> "$A/logs/$n.log"
    [ -e "$W/lost" ] && [ $k = H_s1 ] && { echo "2026-01-01 00:00:00 JOB FAILED: arm H seed 1: the trainer stopped twice" >> "$log"; exit 0; }
    echo "{\"seed\": $3}" > "$O/curves/$k.json"; echo "{\"losses\": {}}" > "$O/repeat_$k.json"; echo ok > "$O/logs/export_$k.log"; echo 18000 > "$O/DONE_$k"
    echo "2026-01-01 00:00:00 JOB DONE arm $2 seed $3" >> "$log"
else
    ls $O | grep -c '^DONE_' >> "$W/marks_at_scoring.txt"; cp "$W/score.json" "$O/score.json"; echo SCORE > "$O/logs/score.log"
    echo "2026-01-01 00:00:00 JOB DONE scoring" >> "$log"
fi
EOS
    chmod +x "$W"/bin/*; export PATH=$W/bin:$PATH S334_HOME=$H S334_REPO=$M S334_POLL=1
    touch "$R/adni/logs/adni_n4_96_codebatch_predict0_c20_20k_j0_aerecon_s1.log"  # an older stage's, not to be touched or copied
    bash -c "$(cat "$C/stage334/wait334.sh")" wait334.sh > "$W/wait1.log" 2>&1; cut -c1-220 "$W/wait1.log" | head -16
    [ "$(tr '\n' ' ' < "$W/calls.txt")" = "burden-s334-h-s42 burden-s334-z-s42 burden-s334-h-s1 burden-s334-z-s1 burden-s334-h-s2 burden-s334-z-s2 burden-s334-score " ] && [ "$(cat "$W/marks_at_scoring.txt")" = 6 ] \
        && grep -q 'could not submit burden-s334-z-s42 (error: the server is busy)' "$W/wait1.log" && [ -s "$H/score.json" ] && [ "$(ls "$H/curves" | wc -l)" = 6 ] && [ "$(ls "$H"/repeat_*.json | wc -l)" = 6 ] \
        && [ "$(ls "$H/logs" | grep -c adni_n4_96)" = 5 ] && grep -q 'not copied (looks like a subject ID on 1 lines): logs/adni_n4_96_codebatch_predict0_c512_20k_j0_aeenc_scanonly_s2' "$W/wait1.log" \
        && grep -q 'j0p75-s42 at 20000; .*j0-s1 at 20000\|j0-s1 at 20000; .*j0p75-s42 at 20000' "$W/wait1.log" \
        && [ -z "$(ls -d "$H"/back.* 2> /dev/null)" ] && grep -q '^NOT READ: a gate fails' "$H/rules.txt" && echo "MOCK WAIT PASSES"
    bash -c "$(cat "$C/stage334/wait334.sh")" wait334.sh > "$W/wait2.log" 2>&1; [ "$(wc -l < "$W/calls.txt")" = 7 ] && echo "started again: nothing submitted twice"
    rm -r "$R/adni/stage334" "$H/submitted.txt" "$R"/adni/logs/*; touch "$W/lost"
    bash -c "$(cat "$C/stage334/wait334.sh")" wait334.sh > "$W/wait3.log" 2>&1; status=$?
    tail -n 2 "$W/wait3.log" | cut -c1-160; [ $status = 1 ] && grep -q 'nothing scored' "$W/wait3.log" && ! tail -n 1 "$W/calls.txt" | grep -q score && echo "MOCK WAIT failure PASSES"
fi
