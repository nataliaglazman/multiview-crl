#!/bin/bash
# Stage 426: the training job script itself, both arms, on made-up scans, on the processor (after world426.sh), beside stage 416's mock runs of F16 (100 steps stand for 20,000, 3 people a step). Regions g09 and
# g10 in one job, killed after a save (a pod moved by Run:ai), started again, and a third time. Then the time limit, the stop at a wrong step 0 and gate G2 are provoked.   bash mock426.sh WORK
set -uo pipefail
W=$1 PY=/home/ng24/miniconda3/envs/monai_env/bin/python; cd "$W/checkout" || exit 1
D=out/burden_feasibility_20261102; A=$D/adni O=$D/adni/stage426 H=$D/stage426 F=/data/natalia/stage416_trial/checkout/$D/adni/runs
echo 600 > /proc/self/oom_score_adj
mkdir -p "$W/bin"; printf '#!/bin/bash\ncase "$1" in */run426.py | */window330.py) exec %s %s "$@" ;; esac\nexec %s "$@"\n' "$PY" "$W/checkout/$H/det426.py" "$PY" > "$W/bin/python"; chmod +x "$W/bin/python"
export PATH=$W/bin:$(dirname $PY):$PATH CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 PYTHONWARNINGS=ignore MALLOC_MMAP_MAX_=0 MALLOC_TRIM_THRESHOLD_=100000000000 S426_MOVES=2
[ -n "${GO_ON:-}" ] || rm -rf "${O:?}" "$W"/{s,t}.log
rm -rf "$A/runs"; mkdir -p "$A/runs"; cp -r "$F"/*_F16_g{09,10}_codebatch*_s42 "$A/runs/"; sed -i 's/"device": "cuda"/"device": "cpu"/' "$A"/runs/*/report.json  # stage 416 made them on a card
sed -i -E "s/--batch-size [0-9]+/--batch-size 3/" "$D/reference/flags.txt"
export S426_STEPS=100 S426_EVERY=50 S426_SAVE=20 S426_REBUILD=25 S426_PAUSE=1 S426_REGIONS="g09 g10"
short() { cut -c1-${1:-300} | sed 's/^20[0-9-]* [0-9:]* //'; }
rehearse() { # ARM LOG
    local arm=$1 log=$W/$2 pid i before
    setsid bash "$H/job_train426.sh" "$arm" >> "$log" 2>&1 & pid=$!
    for i in $(seq 36000); do [ "$(ls "$O"/runs/*_"$3"_*/model_00050.pt 2> /dev/null | wc -l)" -ge $(wc -w <<< "$S426_REGIONS") ] && break; kill -0 $pid 2> /dev/null || break; sleep .1; done
    pkill -KILL -s "$pid"; wait $pid 2> /dev/null; echo "$arm: stopped the job; done marks $(ls "$O"/DONE_"$arm"* 2> /dev/null | wc -l); clock $(cat "$O/seconds_$arm")"
    SECONDS=0; bash "$H/job_train426.sh" "$arm" >> "$log" 2>&1; echo "$arm: second start $SECONDS s, clock $(cat "$O/seconds_$arm")"; short 700 < "$log"
    grep -ah "^resumed at\|^small matches\|^fine-detail\|^step 0 against" "$O"/logs/adni*.log | cut -c1-200
    before=$(find "$O" -type f ! -name '*.log' ! -name 'seconds_*' -printf '%p %s %T@\n' | sort | sha256sum); bash "$H/job_train426.sh" "$arm" | tail -n 1 | short
    [ "$before" = "$(find "$O" -type f ! -name '*.log' ! -name 'seconds_*' -printf '%p %s %T@\n' | sort | sha256sum)" ] && echo "$arm: a third start changes nothing"
}
# GO_ON=1: S was trained, stopped and started again in an earlier start of this script (mock_first.log)
if [ -n "${GO_ON:-}" ]; then S426_REGIONS="g09 g10" bash "$H/job_train426.sh" S | short; else rehearse S s.log own16w4; fi
export S426_REGIONS=g09; rehearse T t.log fine16w4
ls "$O/exports" "$O/curves" "$O/tasks"
echo "== provoked: each must be refused, and leave no DONE mark"
export S426_REGIONS=g09; run=$(ls -d "$O"/runs/*_g09_own16w4_*); log=$O/logs/$(basename "$run").log; cp "$run/report.json" "$W/report.keep"; cp "$log" "$W/log.keep"
refuse() { # WHAT
    rm -f "$O/DONE_S_g09"; bash "$H/job_train426.sh" S 2>&1 | grep "^S g09\|JOB" | short 330 | sed "s/^/$1 -> /"; [ -e "$O/DONE_S_g09" ] && echo "WRONG: accepted"
    cp "$W/report.keep" "$run/report.json"; cp "$W/log.keep" "$log"
}
change() { $PY -c "import json, sys; p = sys.argv[1]; d = json.load(open(p)); exec(sys.argv[2]); json.dump(d, open(p, 'w'))" "$run/report.json" "$1"; }
change "d['history'][0]['heldout']['heldout_loss'] += .006"; refuse "step 0 off by .006 in loss"
change "d['args']['jitter'] = '1.0'"; refuse "another setting"
change "del d['history'][1]"; refuse "an evaluation missing"
change "d['history'][-1]['loss']['global'] = 99."; refuse "usual loss did not halve"
change "d['history'][-1]['loss']['small'] = float('nan')"; refuse "a number is not finite"
sed -i '/^small matches/d' "$log"; refuse "log without the addition's line"
bash "$H/job_train426.sh" S | tail -n 1 | short; bash "$H/job_train426.sh" X | tail -n 1 | short; echo "(the first of these two is the untouched run again)"
S426_LIMIT=1 bash "$H/job_train426.sh" S | tail -n 1 | short
echo "== a wrong step 0 must stop the whole job before the first step"
old=$(ls -d "$A"/runs/*_g10_*); mv "$O" "$O.good"; cp "$old/report.json" "$W/f16.keep"
$PY -c "import json, sys; p = sys.argv[1]; d = json.load(open(p)); d['history'][0]['heldout']['heldout_loss'] += .5; json.dump(d, open(p, 'w'))" "$old/report.json"
S426_REGIONS="g09 g10" bash "$H/job_train426.sh" S | short 400; echo "saved networks after step 0: $(ls "$O"/runs/*/model_00[1-9]*.pt 2> /dev/null | wc -l)"; bash "$H/job_train426.sh" S | tail -n 1 | short; cp "$W/f16.keep" "$old/report.json"; rm -rf "${O:?}"; mv "$O.good" "$O"
echo "== a changed file must be refused"; echo "#" >> "$H/curve426.py"; bash "$H/job_train426.sh" S | tail -n 1 | short; sed -i '$d' "$H/curve426.py"
echo "files of this stage outside adni/stage426: $(find "$A" -path "$O" -prune -o -newer "$W/s.log" -type f -print | grep -v /runs/ | wc -l)"
echo "MOCK 426 END"
