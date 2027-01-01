#!/bin/bash
# Stage 416: the training job script itself, both arms, on made-up scans (after world416.sh).   bash mock416.sh WORK
# Stage 330's own job first trains F16's runs (its 100 steps stand for 20,000, 50 for 2,000: the trainer prints its loss every 50). L: regions g09 and g10 in one job, killed after a save (a pod moved by Run:ai), started again and a third time. X: g03 alone (a
# one-region job), the same. Then gate G2 is made to fail on purpose, and wrong inputs are refused.
set -uo pipefail
W=$1 PY=/home/ng24/miniconda3/envs/monai_env/bin/python; cd "$W/checkout" || exit 1
D=out/burden_feasibility_20261102; A=$D/adni O=$D/adni/stage416 H=$D/stage416
echo 600 > /proc/self/oom_score_adj
# the PC's card is shared: under 2 GB for this rehearsal. So the scripts go through cap416.py (0.55 GB a run in the two-region job, 1.2 GB alone) and this checkout's recipe has 3 people a step in place of 32
mkdir -p "$W/bin"; printf '#!/bin/bash\ncase "$1" in */region416.py | */window330.py) exec %s %s "$@" ;; esac\nexec %s "$@"\n' "$PY" "$W/checkout/$D/stage416/cap416.py" "$PY" > "$W/bin/python"; chmod +x "$W/bin/python"
export S416_CAP=0.55 PATH=$W/bin:$(dirname $PY):$PATH PYTHONDONTWRITEBYTECODE=1 PYTHONWARNINGS=ignore MALLOC_MMAP_MAX_=0 MALLOC_TRIM_THRESHOLD_=100000000000
rm -rf "$A"/{runs,logs,preempted} "$A"/stage330/{ckpt,exports,curves,logs} "$A"/stage330/DONE_F16* "${O:?}" "$W"/{l,x}.log
export S330_STEPS=100 S330_EVERY=50 S330_SAVE=20 S330_REBUILD=25 S330_PAUSE=1
sed -i "s/--batch-size 32/--batch-size 3/" "$D/reference/flags.txt"
for g in "g09 g10" g03; do bash "$D/stage330/job_train.sh" F16 42 $g | tail -n 1 | cut -c21-; done
export S416_START=100 S416_EVERY=50 S416_SAVE=20 S416_REBUILD=25 S416_PAUSE=1
old() { echo "$A/runs/adni_n4_192_F16_$1_codebatch_predict0_c32_20k_j3_aeenc_scanonly_s42"; }
bash "$H/job_train416.sh" L g09 | tail -n 1 | cut -c21-   # refused: another saved network than the checked one
for g in g03 g09 g10; do sed -i "s/\[$g\]=[0-9a-f]*/[$g]=$(sha256sum "$(old $g)/model_00100.pt" | cut -c1-12)/" "$H/job_train416.sh"; done
rehearse() { # ARM LOG STEPS EXPORTS gPP...
    local arm=$1 log=$W/$2 pid i before; export S416_STEPS=$3 S416_EXPORTS=$4; shift 4
    setsid bash "$H/job_train416.sh" "$arm" "$@" >> "$log" 2>&1 & pid=$!
    for i in $(seq 12000); do [ "$(for g in "$@"; do ls "$O"/runs/*_"$g"_*/model_00100.pt 2> /dev/null; done | wc -l)" = $# ] && break; kill -0 $pid 2> /dev/null || break; sleep .1; done
    kill -9 -- "-$pid"; wait $pid 2> /dev/null; echo "$arm: stopped the job; done marks $(ls "$O"/DONE_"$arm"* 2> /dev/null | wc -l)"
    SECONDS=0; bash "$H/job_train416.sh" "$arm" "$@" >> "$log" 2>&1; echo "$arm: second start $SECONDS s"; cut -c1-260 "$log" | sed 's/^20[0-9-]* //'
    for g in "$@"; do grep -ah "^started from\|^resumed at\|^i-Mix" "$O"/logs/adni*_"$g"_*.log | cut -c1-230; done
    before=$(find "$O" -type f ! -name '*.log' -printf '%p %s %T@\n' | sort | sha256sum); bash "$H/job_train416.sh" "$arm" "$@" | tail -n 1 | cut -c21-
    [ "$before" = "$(find "$O" -type f ! -name '*.log' -printf '%p %s %T@\n' | sort | sha256sum)" ] && echo "$arm: a third start changes nothing"
}
rehearse L l.log 150 "50 100 150" g09 g10
export S416_CAP=1.2; rehearse X x.log 250 "100 150 200 250" g03
ls "$O/exports" "$O/curves"
echo "files of this stage outside adni/stage416: $(find "$A" -path "$O" -prune -o -newer "$W/l.log" -type f -print | wc -l)"
echo "== G2 provoked: each must be refused, and leave no DONE mark"
S416_STEPS=150 S416_EXPORTS="50 100 150"; run=$(ls -d "$O"/runs/*_g09_*); log=$O/logs/$(basename "$run").log; cp "$run/report.json" "$W/report.keep"; cp "$log" "$W/log.keep"
refuse() { # WHAT ARM gPP
    rm -f "$O/DONE_$2_$3"; bash "$H/job_train416.sh" "$2" "$3" 2>&1 | grep "^$2 $3\|JOB" | sed 's/^20[0-9-]* [0-9:]* //' | sed "s/^/$1 -> /" | cut -c1-330; [ -e "$O/DONE_$2_$3" ] && echo "WRONG: accepted"
    cp "$W/report.keep" "$run/report.json"; cp "$W/log.keep" "$log"
}
sed -i '/^started from/d' "$log"; refuse "log without the started line" L g09
sed -i "s/^started from .*g09/$(printf 'started from out\/other_g09')/" "$log"; refuse "log names another network" L g09
$PY - "$run/report.json" loss <<'END'
import json, sys
p, _ = sys.argv[1:]; d = json.load(open(p)); d["history"][0]["heldout"]["heldout_loss"] += .006; json.dump(d, open(p, "w"))
END
refuse "step 0 off by .006 in loss" L g09
$PY -c "import json, sys; p = sys.argv[1]; d = json.load(open(p)); d['args']['jitter'] = '1.0'; json.dump(d, open(p, 'w'))" "$run/report.json"; refuse "another setting" L g09
$PY -c "import json, sys; p = sys.argv[1]; d = json.load(open(p)); del d['history'][2]; json.dump(d, open(p, 'w'))" "$run/report.json"; refuse "an evaluation missing" L g09
run=$(ls -d "$O"/runs/*_g03_*) log=$O/logs/$(basename "$(ls -d "$O"/runs/*_g03_*)").log; cp "$run/report.json" "$W/report.keep"; cp "$log" "$W/log.keep"; S416_STEPS=250 S416_EXPORTS="100 150 200 250"
$PY -c "import json, sys; p = sys.argv[1]; d = json.load(open(p)); d['history'][-1]['loss']['global'] = 99.; json.dump(d, open(p, 'w'))" "$run/report.json"; refuse "clean loss did not halve" X g03
sed -i '/^i-Mix/d' "$log"; refuse "log without the i-Mix line" X g03
bash "$H/job_train416.sh" X g04 | tail -n 1 | cut -c21-; bash "$H/job_train416.sh" Y g03 | tail -n 1 | cut -c21-
S416_STEPS=150 S416_EXPORTS="50 100 150" bash "$H/job_train416.sh" L g09 | tail -n 1 | cut -c21-; bash "$H/job_train416.sh" X g03 | tail -n 1 | cut -c21-   # the untouched files again: accepted
echo "MOCK 416 END"
