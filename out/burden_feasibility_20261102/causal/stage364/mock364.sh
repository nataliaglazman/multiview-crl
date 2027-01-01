#!/bin/bash
# Stage 364: its jobs on made-up scans, in a copy of stage 355's rehearsal folder; processor only.   bash mock364.sh WORK > mock364.log     (WORK: a new folder)
set -uo pipefail
cd "$(dirname "$0")/../../../.." || exit 1
echo 600 > /proc/self/oom_score_adj
D=out/burden_feasibility_20261102 C=$PWD/out/burden_feasibility_20261102/causal W=${1:?} bad=0
[ ! -e "$W" ] || { echo "$W exists"; exit 1; }
export PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES= PYTHONWARNINGS=ignore PATH=/home/ng24/miniconda3/envs/monai_env/bin:$PATH MALLOC_MMAP_MAX_=0 MALLOC_TRIM_THRESHOLD_=100000000000
expect() { if grep -q -- "$2" <<< "$1"; then echo "ok: $(tail -n 1 <<< "$1" | cut -c1-260)"; else echo "WRONG, wanted '$2': $(tail -n 2 <<< "$1" | cut -c1-300)"; bad=1; fi; }
expect "$(PYTHONPATH=$C/stage364:$C/stage355 python "$C/stage364/test_judge364.py" 2>&1)" "JUDGE TEST PASSES"
mkdir -p "$W" && cp -r ~/s355_mock4/checkout "$W/checkout" && cd "$W/checkout" || exit 1
A=$D/adni H=$D/stage364 O=$D/adni/stage364; mkdir -p "$H"; cp "$C"/stage364/{score364.py,recount364.py,job_train364.sh,job_score364.sh} "$H/"; echo C > "$A/stage353/CHOICE"
(cd "$A/stage355" && sha256sum bank_spots32/* bank_spots32x4/*) > "$H/banks.sha256"
sed -i "s/OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8/OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4/; s#stage364/banks.sha256:[0-9a-f]*#stage364/banks.sha256:$(sha256sum "$H/banks.sha256" | cut -c1-12)#" "$H/job_train364.sh"
export S364_STEPS=100 S364_EVERY=50 S364_SAVE=10 S364_REBUILD=20 S364_PAUSE=1
job() { bash "$H/job_train364.sh" "$@" 2>&1; }
expect "$(job con_32_s42)" "no such run"; expect "$(job con_16_s1)" "no such run"
cp "$H/banks.sha256" "$W/sums"; cp "$A/stage355/bank_spots32/bank_meta.json" "$W/meta"; echo '{"x": 1}' > "$A/stage355/bank_spots32/bank_meta.json"; expect "$(job con_32_s1)" "the scans are not stage 355's"; cp "$W/meta" "$A/stage355/bank_spots32/bank_meta.json"
expect "$(job con_32x4_s1)" "no pilot run"
setsid bash "$H/job_train364.sh" con_32_s1 > "$W/con.log" 2>&1 & pid=$!
RC=$A/runs/adni_n4_96_spots32_codebatch_predict0_c512_20k_j1p5_aeenc_scanonly_s1
for i in $(seq 6000); do [ -e "$RC/model_00050.pt" ] && break; kill -0 $pid 2> /dev/null || break; sleep .1; done
kill -9 -- "-$pid"; wait $pid 2> /dev/null; echo "stopped con_32_s1; saves: $(ls "$RC/resume.pt" 2> /dev/null | wc -l)"
job con_32_s1 > "$W/con2.log" & job ae_32_s1 > "$W/ae.log" & wait
# 100 steps are too few for the autoencoder's loss to halve; that gate must then stop the job, and with a higher bar the rest is tried
expect "$(cat "$W/con2.log")" "JOB DONE con_32_s1"; grep -a "continued on" "$A/logs/$(basename "$RC").log" | cut -c1-120
tail -n 1 "$W/ae.log"
if grep -q "GATE: the training loss did not halve" "$W/ae.log"; then
    echo "the gate on the training loss stopped the autoencoder's short run; tried again with a bar no run misses"
    sed -i 's/HALF = 512, 355, 1000, 42, 0.05, 0.5/HALF = 512, 355, 1000, 42, 0.05, 5.0/' "$D/stage355/pilot355.py"; sed -i "s/stage355\/pilot355.py:2d7a858535a8/stage355\/pilot355.py:$(sha256sum "$D/stage355/pilot355.py" | cut -c1-12)/" "$H/job_train364.sh"
    job ae_32_s1 > "$W/ae.log"; cp "$C/stage355/pilot355.py" "$D/stage355/pilot355.py"
fi
expect "$(cat "$W/ae.log")" "JOB DONE ae_32_s1"
expect "$(cp "$C/stage364/job_train364.sh" "$W/real.sh"; grep -c 'step [0-9]*: T1\|R2' "$W/con2.log" "$W/ae.log" | tr '\n' ' ')" "con2.log:0 .*ae.log:0"
# a run that differs in more than the seed; a run with the pilot's seed
L=$A/logs/$(basename "$RC").log PR=$A/runs/adni_n4_96_spots32_codebatch_predict0_c512_20k_j1p5_aeenc_scanonly_s42/report.json
check() { PYTHONPATH=$H:$D/stage355 python "$H/score364.py" run "$1" "$L" "$PR" con_32_s1 100 50 "$W/x.json" 2>&1; }
expect "$(check "$RC/report.json")" "settings as the pilot's but for the seed"
sed 's/"jitter": "1.5"/"jitter": "3.0"/' "$RC/report.json" > "$W/other.json"; expect "$(check "$W/other.json")" "in more than the seed"
sed 's/"seed": "1"/"seed": "2"/' "$RC/report.json" > "$W/other.json"; expect "$(check "$W/other.json")" "in more than the seed"
python - "$RC" "$A/runs" "$O/ckpt" <<'P' || bad=1
import sys, torch
from pathlib import Path
load = lambda f: torch.load(f, map_location="cpu", weights_only=False)
far = lambda a, b: max(float((a[p][k].double() - b[p][k].double()).abs().max()) for p in ("model", "pool") for k in a[p] if a[p][k].numel())
run, runs, ckpt = map(Path, sys.argv[1:])
a, b = load(ckpt / "con_32_s1_step00000/model.pt"), load(ckpt / "ae_32_s1_step00000/model.pt")
old = load(ckpt.parent.parent / "stage355/ckpt/con_32_step00000/model.pt")
print(f"step 0, seed 1: contrastive against autoencoder {far(a, b):.1e}; against the pilot's seed 42 {far(a, old):.1e}")
sys.exit(not (far(a, b) == 0 and far(a, old) > 1e-3))
P
# the scoring, on made-up codes with known answers
unset S364_STEPS S364_EVERY; export S364_SIDE=2 S364_THREADS=4 S364_PEOPLE=68
score() { bash "$H/job_score364.sh" 2>&1; }
expect "$(score)" "nothing is read before all twelve are"
for world in lead reverse; do
    mkdir -p "$W/aside_$world"; mv "$O" "$W/aside_$world/"; mkdir -p "$O"
    PYTHONPATH=$D/stage355:$D/stage345:$D/stage343:$D/stage340:$D/stage330:$D/stage317:$D/stage305:$D/stage281:$D/stage260:$D/stage222:$D/stage251:$D/stage187:$D/stage288:$D/stage90:$D:out/regional_pilot_20261028/shim:. python "$C/stage364/world364.py" "$A" $world || bad=1
    expect "$(score)" "JOB DONE score"
    cat "$O/result.txt" "$O/logs/recount.log"
    [ $world = lead ] && word="CONTRASTIVE LEADS" || word="THE AUTOENCODER LEADS"
    [ "$(grep -cE "^[AB]\. .*: $word\. Gap" "$O/result.txt")" = 2 ] || { echo "WRONG: not $word twice"; bad=1; }
    again() { mv "$O"/DONE_score "$W/done_$world$RANDOM$RANDOM"; mv "$O"/result.* "$W/aside_$world/"; }
    if [ $world = lead ]; then
        again; cp "$O/curves/ae_32_s2.json" "$W/curve"; sed -i 's/"last": 0.1/"last": 1.9/' "$O/curves/ae_32_s2.json"; expect "$(score)" "a gate does not pass"; [ ! -e "$O/result.txt" ] || bad=1; cp "$W/curve" "$O/curves/ae_32_s2.json"
        cp "$A/stage355/parts/con_32.npz" "$W/part.npz"; python - "$A/stage355/parts/con_32.npz" <<'P'
import sys, numpy as np
z = dict(np.load(sys.argv[1])); z["r"][-1, 0, 0] += 1e-4; np.savez(sys.argv[1], **z)
P
        said=$(score); expect "$said" "a gate does not pass"; expect "$said" "away from stage 355's saved reads"; cp "$W/part.npz" "$A/stage355/parts/con_32.npz"
        python - "$O/parts/con_32_s1.npz" <<'P'
import sys, numpy as np
z = dict(np.load(sys.argv[1])); z["r"][-1, 1, 0] += 1e-4; np.savez(sys.argv[1], **z)
P
        expect "$(score)" "RECOUNT DISAGREES"; [ ! -e "$O/result.txt" ] || bad=1
    fi
done
[ $bad = 0 ] && echo "MOCK 364 PASSES" || echo "MOCK 364 FAILS"
