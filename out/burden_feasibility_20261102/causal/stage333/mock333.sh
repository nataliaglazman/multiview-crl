#!/bin/bash
# Stage 333's scripts on made-up scans and codes, in a folder laid out like the cluster's checkout.
#   ADNI_WIDTH=<folder with the cluster's adni_width.py> bash mock333.sh train WORK    job_train.sh: R trained first with stage 267's own
#            trainer and loader; the job killed once S has a save (a pod moved by Run:ai), started again, and a third time. All under
#            deterministic algorithms, so that equal means equal in every bit
#   bash mock333.sh score WORK LOOK.json       job_score.sh, killed while it reads, started again; its report must equal the in-process
#            one (test_score333.py moves LOOK.json)
#   bash mock333.sh wait WORK LOOK.json        wait333.sh with ssh and runai replaced by local ones
set -uo pipefail
cd "$(dirname "$0")/../../../.." || exit 1
ROOT=$PWD D=out/burden_feasibility_20261102 C=$PWD/out/burden_feasibility_20261102/causal PY=/home/ng24/miniconda3/envs/monai_env/bin/python
WHAT=$1 W=$2; shift 2
[ ! -e "$W" ] || { echo "$W exists"; exit 1; }
echo 600 > /proc/self/oom_score_adj
export PYTHONDONTWRITEBYTECODE=1
M=$W/checkout; R=$M/$D; mkdir -p "$R"/{stage333,adni/logs} "$W/bin"
if [ "$WHAT" = train ]; then
    mkdir -p "$R"/{stage305,stage301,stage267,stage228,stage90,adni/runs} "$M/out/regional_pilot_20261028"
    cp "$C"/stage333/{whole333.py,job_train.sh} "$R/stage333/"; cp "$C/stage305/region305.py" "$R/stage305/"; cp "$C/stage267/warm.py" "$R/stage267/"
    cp "$C"/stage301/{warm.py,run_resumable.sh,resume301.py} "$R/stage301/"; cp "$C"/stage228/{warm.py,export228.py} "$R/stage228/"
    cp "$ADNI_WIDTH/adni_width.py" "$R/stage90/"; cp $D/*.py "$R/"; rm -f "$R/adni_width.py"; cp -r $D/reference "$R/reference"
    ln -s "$ROOT/out/regional_pilot_20261028/shim" "$M/out/regional_pilot_20261028/shim"
    for p in training models data eval utils; do ln -s "$ROOT/$p" "$M/$p"; done
    "$PY" - "$W/bank_n4_96" <<'EOT'
import json, sys
from pathlib import Path
import numpy as np
root, rng = Path(sys.argv[1]), np.random.default_rng(333)  # smooth anatomy shared by both scans, noise of its own; 48 voxels wide
root.mkdir(parents=True); (root / "bank_meta.json").write_text(json.dumps({"made": "mock333.sh"}))
number = 0
for split, n in (("train", 72), ("val", 34), ("test", 34)):
    shared = rng.standard_normal((n, 6, 6, 6), dtype=np.float32).repeat(8, 1).repeat(8, 2).repeat(8, 3)
    for view, sign in (("t1", 1), ("flair", -1)):
        np.save(root / f"{split}_{view}.npy", (sign * shared + 0.4 * rng.standard_normal(shared.shape, dtype=np.float32)).astype(np.float16))
    np.save(root / f"{split}_ids.npy", np.array([f"made{number + i:04d}" for i in range(n)])); number += n
EOT
    # python as the job calls it, but a training runs under deterministic algorithms (stage 301's launcher)
    printf '#!/bin/bash\ncase "$1 ${2:-}" in *whole333.py" train") exec %s %s/stage301/det301.py "$@" ;; esac\nexec %s "$@"\n' "$PY" "$C" "$PY" > "$W/bin/python"
    chmod +x "$W/bin/python"
    export PATH=$W/bin:$PATH S333_BANK=$W/bank_n4_96 S333_STEPS=60 S333_EVERY=20 S333_SAVE=10 S333_REBUILD=20 S333_PAUSE=1
    export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONWARNINGS=ignore
    cd "$M" || exit 1
    A=$D/adni O=$D/adni/stage333 E=codebatch_predict0_c512_20k SHIM=out/regional_pilot_20261028/shim:.
    OLD=adni_n4_96_${E}_j3_aeenc_scanonly_s42 NEW=adni_n4_96_${E}_j1p5_aeenc_scanonly_s42
    FLAGS=(--pool tail --t1key t1 --real --rotate 3 --patch-weight 0 --contrastive-loss-type infonce --predict-weight 0 --content-units 512 --code-batches 20
        --code-neighbours 31 --keep-checkpoints --backbone ae --cut-residual --seed 42)
    PYTHONPATH=$D/stage267:$D/stage90:$D:$SHIM "$PY" "$C/stage301/det301.py" "$D/stage267/warm.py" "$W/bank_n4_96" "$A/runs/$OLD" cold 500 500 "${FLAGS[@]}" --jitter 3 > "$A/logs/$OLD.log" 2>&1
    echo "R by stage 267's trainer and loader: $(tail -n 1 "$A/logs/$OLD.log" | cut -c1-120)"
    setsid bash "$D/stage333/job_train.sh" 42 >> "$W/job.log" 2>&1 & pid=$!
    for i in $(seq 1500); do [ -e "$A/runs/$NEW/model_00020.pt" ] && break; kill -0 $pid 2> /dev/null || break; sleep .1; done
    kill -9 -- "-$pid"; wait $pid 2> /dev/null
    echo "stopped the job; saves: $(ls "$A"/runs/*/resume.pt 2> /dev/null | wc -l); done marks: $(ls "$O"/DONE_* 2> /dev/null | wc -l)"
    bash "$D/stage333/job_train.sh" 42 >> "$W/job.log" 2>&1
    cut -c1-420 "$W/job.log"
    echo "resume lines $(grep -c '^resumed at step' "$A/logs/$NEW.log"); $(head -1 "$A/logs/$NEW.log" | grep -oE -- '--(jitter|resume-every) [0-9.]+' | tr '\n' ' ')"
    before=$(ls -l --time-style=full-iso "$O/exports" | sha256sum); bash "$D/stage333/job_train.sh" 42 | tail -n 1 | cut -c21-
    [ "$before" = "$(ls -l --time-style=full-iso "$O/exports" | sha256sum)" ] && echo "a third start changes nothing"
    # S unbroken with the trainer's own loader, and the repeat with S's moves: gate P must tell them apart
    PYTHONPATH=$D/stage301:$D/stage90:$D:$SHIM "$PY" "$C/stage301/det301.py" "$D/stage301/warm.py" "$W/bank_n4_96" "$W/unbroken" cold 60 20 "${FLAGS[@]}" --jitter 1.5 > "$W/unbroken.log" 2>&1 &
    PYTHONPATH=$D/stage301:$D/stage305:$D/stage90:$D:$SHIM "$PY" "$C/stage301/det301.py" "$D/stage333/whole333.py" train "$W/bank_n4_96" "$W/other_j1p5_s42" cold 500 500 "${FLAGS[@]}" --jitter 1.5 > "$W/other.log" 2>&1 &
    wait
    "$PY" "$D/stage333/whole333.py" repeat "$A/logs/$OLD.log" "$A/runs/$OLD/report.json" "$W/other.log" "$A/runs/$NEW/report.json" "$W/other.json" > /dev/null
    # a run whose report names other moves is refused
    rm "$O/DONE_s42"; cp "$A/runs/$NEW/report.json" "$W/report.json"; sed -i 's/"jitter": "1.5"/"jitter": "3.0"/' "$A/runs/$NEW/report.json"
    bash "$D/stage333/job_train.sh" 42 | tail -n 1 | cut -c21-140; [ ! -e "$O/DONE_s42" ] && echo "refused"; cp "$W/report.json" "$A/runs/$NEW/report.json"
    "$PY" - "$O" "$A" "$W" "$OLD" "$NEW" <<'EOT'
import glob, json, sys
import numpy as np, torch
o, a, w, old, new = sys.argv[1:]
bad = []
def same(x, y):
    x, y = (torch.load(f, map_location="cpu", weights_only=False) for f in (x, y))
    def walk(p, q):
        if isinstance(p, dict): return p.keys() == q.keys() and all(walk(p[k], q[k]) for k in p)
        if isinstance(p, (list, tuple)): return len(p) == len(q) and all(map(walk, p, q))
        return torch.equal(p, q) if torch.is_tensor(p) else np.array_equal(p, q) if isinstance(p, np.ndarray) else True
    return walk(x, y)
r = json.load(open(f"{o}/repeat_s42.json"))
if any(x != y for x, y in r["losses"].values()): bad.append(f"the repeat's losses differ from R's: {r['losses']}")
if r["start"]["R"] != r["start"]["S"]: bad.append(f"before training: {r['start']}")
if not same(f"{a}/runs/{old}/model_00500.pt", f"{o}/repeat/{old.replace('_20k_', '_500_')}/model_00500.pt"): bad.append("the repeat's weights differ from R's")
if not same(f"{a}/runs/{new}/model_00060.pt", f"{w}/unbroken/model_00060.pt"): bad.append("S, stopped and continued, differs from an unbroken run")
if same(f"{a}/runs/{new}/model_00060.pt", f"{a}/runs/{new}/model_00040.pt"): bad.append("weights that must differ are called equal")
far = [k for k, (x, y) in json.load(open(f"{w}/other.json"))["losses"].items() if abs(x - y) > max(.005, .02 * x)]
print("steps where moves of half the size break gate P:", ", ".join(far) or "none")
if not far: bad.append("gate P does not see other moves")
c = json.load(open(f"{o}/curves/s42.json")); codes = {}
for k in sorted({c["stop"], 60}):
    d = np.load(f"{o}/exports/{new}_step{k:05d}.npz"); m = json.loads(str(d["meta"])); codes[k] = d["code_val"]
    if (m["step"], m["run"]) != (k, f"{new}_step{k:05d}") or d["code_train"].shape != (2, 72, 512) or d["code_test"].shape != (2, 34, 512) or not m["bank"].endswith("bank_n4_96"): bad.append((k, m))
if len(glob.glob(f"{o}/exports/*.npz")) != len(codes): bad.append("another number of exports")
print("S stops at", c["stop"], "losses", [round(x["heldout_loss"], 3) for x in c["curve"]], "training loss", c["training_loss"])
print("MOCK TRAIN", "FAILS " + str(bad) if bad else "PASSES")
EOT
elif [ "$WHAT" = score ]; then
    for x in training models data eval utils; do ln -s "$ROOT/$x" "$M/$x"; done
    ln -s "$ROOT/out/regional_pilot_20261028" "$M/out/"
    for f in "$ROOT/$D"/*.py; do ln -s "$f" "$R/"; done
    for s in 90 187 222 251 260 281 288 305 317 330; do ln -s "$C/stage$s" "$R/stage$s"; done
    rmdir "$R/adni/logs" "$R/adni"; "$PY" "$C/stage333/test_score333.py" world "$R" || exit 1
    cp "$C/stage333/score333.py" "$R/stage333/"; mkdir -p "$R/adni/logs"
    sed -e 's/^threads 16$/threads 3/' -e 's/^threads 4$/threads 1/' "$C/stage333/job_score.sh" > "$R/stage333/job_score.sh"
    printf '#!/bin/bash\ncase "$1" in -c) exec %s "$@" ;; esac\nexec %s %s/test_score333.py driver "$@"\n' "$PY" "$PY" "$C/stage333" > "$W/bin/python"
    chmod +x "$W/bin/python"; export PATH=$W/bin:$PATH; O=$R/adni/stage333 LOG=$R/adni/logs/stage333_score.log
    setsid bash "$R/stage333/job_score.sh" >> "$LOG" 2>&1 & pid=$!
    while [ "$(find "$O/parts" -name '*.pkl' 2> /dev/null | wc -l)" -lt 5 ]; do sleep 0.1; kill -0 $pid 2> /dev/null || { echo "ended early"; tail -n 3 "$LOG"; exit 1; }; done
    kill -9 -- "-$pid"; wait $pid 2> /dev/null; echo "killed with $(find "$O/parts" -name '*.pkl' | wc -l) reads saved"
    bash "$R/stage333/job_score.sh" >> "$LOG" 2>&1
    echo "second start: $(cat "$O"/logs/read?.log | grep -c ': kept') reads from before, $(cat "$O"/logs/read?.log | grep -c ': read') made"; tail -n 1 "$LOG"
    tail -n 1 "$LOG" | grep -q 'JOB DONE scoring' && "$PY" "$C/stage333/test_score333.py" same "$1" "$O/score.json" || exit 1
    echo "a note on 012_S_3456" >> "$O/logs/more.log"; sed 's/^python "\$S" score.*$/true \\/; s/^for i in 0 1 2 3; do python.*$/true/' "$R/stage333/job_score.sh" > "$R/stage333/job_look.sh"
    bash "$R/stage333/job_look.sh" >> "$LOG" 2>&1; tail -n 1 "$LOG" | cut -c21-
    tail -n 1 "$LOG" | grep -q 'holds a subject ID' || exit 1
    sed -i 's/^THIRD/ THIRD/' "$R/stage333/score333.py"; bash "$R/stage333/job_score.sh" >> "$LOG" 2>&1; tail -n 1 "$LOG" | cut -c21-
    tail -n 1 "$LOG" | grep -q 'score333.py is not' && echo "MOCK SCORE PASSES"
else
    H=$W/pc/stage333; mkdir -p "$H"; ln -s "$C/stage305" "$C/stage317" "$C/stage330" "$W/pc/"; cp "$C/stage333/score333.py" "$H/"; cp "$1" "$W/score.json"
    printf '#!/bin/bash\nexec bash -c "${!#}"\n' > "$W/bin/ssh"
    cat > "$W/bin/runai" <<'EOT'
#!/bin/bash
# training standard submit NAME ... bash -c "cd REPO && bash D/stage333/SCRIPT ARGS >> LOG 2>&1"
name=$4 cmd=${!#} W=$(cd "$(dirname "$0")/.." && pwd)
if [ "$name" = burden-s333-s1 ] && [ ! -e "$W/refused" ]; then touch "$W/refused"; echo "error: the server is busy"; exit 1; fi
echo "$name" >> "$W/calls.txt"
log=$(sed 's/.*>> \([^ ]*\) .*/\1/' <<< "$cmd") args=$(sed 's/.*stage333\/\([^>]*\) >>.*/\1/' <<< "$cmd")
cd "$(sed 's/^cd \([^ ]*\) .*/\1/' <<< "$cmd")" || exit 1
A=out/burden_feasibility_20261102/adni O=out/burden_feasibility_20261102/adni/stage333
mkdir -p $O/{logs,curves}
set -- $args
if [ "$1" = job_train.sh ]; then
    n=adni_n4_96_codebatch_predict0_c512_20k_j1p5_aeenc_scanonly_s$2
    printf 'step     0 eval\nstep 20000 global 0.1\nDONE\n' > "$A/logs/$n.log"; [ $2 = 2 ] && echo "a note on 012_S_3456" >> "$A/logs/$n.log"
    [ -e "$W/lost" ] && [ $2 = 1 ] && { echo "2026-01-01 00:00:00 JOB FAILED: seed 1: the trainer stopped twice" >> "$log"; exit 0; }
    echo "{\"seed\": $2}" > "$O/curves/s$2.json"; echo "{\"losses\": {}}" > "$O/repeat_s$2.json"; echo ok > "$O/logs/export_s$2.log"; echo 18000 > "$O/DONE_s$2"
    echo "2026-01-01 00:00:00 JOB DONE seed $2" >> "$log"
else
    ls $O | grep -c '^DONE_' >> "$W/marks_at_scoring.txt"; cp "$W/score.json" "$O/score.json"; echo SCORE > "$O/logs/score.log"
    echo "2026-01-01 00:00:00 JOB DONE scoring" >> "$log"
fi
EOT
    chmod +x "$W"/bin/*; export PATH=$W/bin:$PATH S333_HOME=$H S333_REPO=$M S333_POLL=1
    bash -c "$(cat "$C/stage333/wait333.sh")" wait333.sh > "$W/wait1.log" 2>&1; cut -c1-200 "$W/wait1.log" | head -14
    [ "$(tr '\n' ' ' < "$W/calls.txt")" = "burden-s333-s42 burden-s333-s1 burden-s333-s2 burden-s333-score " ] && [ "$(cat "$W/marks_at_scoring.txt")" = 3 ] \
        && grep -q 'could not submit burden-s333-s1 (error: the server is busy)' "$W/wait1.log" && [ -s "$H/score.json" ] && [ "$(ls "$H/curves" | wc -l)" = 3 ] && [ "$(ls "$H"/repeat_s*.json | wc -l)" = 3 ] \
        && [ "$(ls "$H/logs" | grep -c adni_n4_96)" = 2 ] && grep -q 'not copied (looks like a subject ID on 1 lines): logs/adni_n4_96_codebatch_predict0_c512_20k_j1p5_aeenc_scanonly_s2' "$W/wait1.log" \
        && [ -z "$(ls -d "$H"/back.* 2> /dev/null)" ] && grep -q '^NOT READ: a gate fails' "$H/rules.txt" && echo "MOCK WAIT PASSES"
    bash -c "$(cat "$C/stage333/wait333.sh")" wait333.sh > "$W/wait2.log" 2>&1; [ "$(wc -l < "$W/calls.txt")" = 4 ] && echo "started again: nothing submitted twice"
    rm -r "$R/adni/stage333" "$H/submitted.txt" "$R"/adni/logs/*; touch "$W/lost"
    bash -c "$(cat "$C/stage333/wait333.sh")" wait333.sh > "$W/wait3.log" 2>&1; status=$?
    tail -n 2 "$W/wait3.log" | cut -c1-160; [ $status = 1 ] && grep -q 'nothing scored' "$W/wait3.log" && ! tail -n 1 "$W/calls.txt" | grep -q score && echo "MOCK WAIT failure PASSES"
fi
