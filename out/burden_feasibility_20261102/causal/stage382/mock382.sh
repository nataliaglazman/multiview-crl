#!/bin/bash
# Stage 382: its jobs on made-up scans and codes, in a copy of the rehearsal folders of stages 355 and 364.   bash mock382.sh WORK > mock382.log     (WORK: a new folder; the training uses this PC's processor)
set -uo pipefail
cd "$(dirname "$0")/../../../.." || exit 1
echo 600 > /proc/self/oom_score_adj
D=out/burden_feasibility_20261102 C=$PWD/out/burden_feasibility_20261102/causal W=${1:?} bad=0 ROOT=$PWD
[ ! -e "$W" ] || { echo "$W exists"; exit 1; }
export PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES= PYTHONWARNINGS=ignore PATH=/home/ng24/miniconda3/envs/monai_env/bin:$PATH MALLOC_MMAP_MAX_=0 MALLOC_TRIM_THRESHOLD_=100000000000
expect() { if grep -q -- "$2" <<< "$1"; then echo "ok: $(grep -- "$2" <<< "$1" | tail -n 1 | cut -c1-300)"; else echo "WRONG, wanted '$2': $(tail -n 2 <<< "$1" | cut -c1-300)"; bad=1; fi; }
expect "$(PYTHONPATH=$C/stage364:$C/stage355 python "$C/stage382/test_judge382.py" 2>&1)" "JUDGE TEST PASSES"
expect "$(python "$C/stage382/test_cubes382.py" 2>&1)" "CUBE TEST PASSES"
expect "$(cat "$C/stage382/check_copy382.log")" "CHECK COPY 382 PASSES $(sha256sum "$C/stage382/warm.py" | cut -c1-12)"
mkdir -p "$W" && cp -r ~/s355_mock4/checkout "$W/checkout" && cd "$W/checkout" || exit 1
A=$D/adni H=$D/stage382 O=$D/adni/stage382; mkdir -p "$H"
for s in 364 371 344 339 328 331 323 318 305 281 260 251 187 208 90; do mkdir -p "$D/stage$s"; cp "$C/stage$s"/*.py "$C/stage$s"/*.json "$D/stage$s/" 2> /dev/null; done
mkdir -p "$D/stage304/quick"; cp "$C"/stage304/quick/*.{py,json} "$D/stage304/quick/"; cp -r "$C"/stage371/cluster_code/. "$D/"; cp "$C/stage371/rules371.md" "$D/stage371/"
cp "$C"/stage345/recount345.py "$D/stage345/"
cp "$C"/stage382/{warm.py,whole382.py,cubes382.py,match382.py,score382.py,bias382.py,recount382.py,world382.py,job_train382.sh,job_score382.sh} "$H/"
(cd "$A/stage355" && sha256sum bank_spots32/*) > "$D/stage364/banks.sha256"
repin() { sed -i "s#$2:[0-9a-f]\{12\}#$2:$(sha256sum "$D/$2" | cut -c1-12)#" "$H/$1"; }
sed -i "s/OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8/OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6 MKL_NUM_THREADS=6/" "$H/job_train382.sh"; repin job_train382.sh stage364/banks.sha256
# stage 364's made-up partner run (100 steps) and its codes
P=~/s364_mock2; RP=adni_n4_96_spots32_codebatch_predict0_c512_20k_j1p5_aeenc_scanonly_s1
cp -r "$P/checkout/$A/runs/$RP" "$A/runs/"; mkdir -p "$A/stage364/exports"; cp "$P"/aside_lead/stage364/exports/con_32_s1_step*.npz "$A/stage364/exports/"
export S382_STEPS=100 S382_EVERY=50 S382_SAVE=10 S382_REBUILD=20 S382_PAUSE=1 S382_MATCH=40
job() { bash "$H/job_train382.sh" "$@" 2>&1; }
if [ "${ONLY:-}" != score ]; then  # ONLY=score: while writing it; such a trial cannot pass
expect "$(job con_32_s1)" "no such run"; expect "$(job swap_32_s42)" "no such run"; expect "$(job swap_32_s2)" "no partner run"
cp "$A/stage355/bank_spots32/bank_meta.json" "$W/meta"; echo '{"x": 1}' > "$A/stage355/bank_spots32/bank_meta.json"; expect "$(job swap_32_s1)" "GATE 1: the scans are not stage 355's"; cp "$W/meta" "$A/stage355/bank_spots32/bank_meta.json"
cp "$H/cubes382.py" "$W/cubes"; echo "# x" >> "$H/cubes382.py"; expect "$(job swap_32_s1)" "stage382/cubes382.py is not"; cp "$W/cubes" "$H/cubes382.py"
setsid bash "$H/job_train382.sh" swap_32_s1 > "$W/swap.log" 2>&1 & pid=$!
RC=$A/runs/adni_n4_96_spots32_cubeswap_codebatch_predict0_c512_20k_j1p5_aeenc_scanonly_s1
for i in $(seq 6000); do [ -e "$RC/model_00050.pt" ] && break; kill -0 $pid 2> /dev/null || break; sleep .1; done
kill -9 -- "-$pid"; wait $pid 2> /dev/null; echo "stopped swap_32_s1; saves: $(ls "$RC/resume.pt" 2> /dev/null | wc -l)"
said=$(job swap_32_s1)
expect "$said" "settings as the partner's but for the swap"; expect "$said" "JOB DONE swap_32_s1"
L=$A/logs/$(basename "$RC").log; expect "$(cat "$L")" "continued on"; expect "$(cat "$L")" "^cube swap"
expect "$(cat "$O/match/swap_32_s1.json")" '"swap"'; expect "$(job swap_32_s1)" "done before this start"
check() { PYTHONPATH=$H:$D/stage364:$D/stage355 python "$H/score382.py" run "$1" "$2" "$A/runs/$RP/report.json" swap_32_s1 100 50 "$W/x.json" 2>&1; }
sed 's/"jitter": "1.5"/"jitter": "3.0"/' "$RC/report.json" > "$W/other.json"; expect "$(check "$W/other.json" "$L")" "GATE 2"
sed 's/"cube_swap": "True"/"cube_swap": "False"/' "$RC/report.json" > "$W/other.json"; expect "$(check "$W/other.json" "$L")" "GATE 2"
sed 's/^step \+100 global [0-9.]*/step   100 global nan/' "$L" > "$W/other.log"; expect "$(check "$RC/report.json" "$W/other.log")" "GATE 4"
sed 's/^step \+100 global [0-9.]*/step   100 global 9.000/' "$L" > "$W/other.log"; expect "$(check "$RC/report.json" "$W/other.log")" "GATE 4: the training loss did not halve"
else mkdir -p "$O"; bad=1; fi
# the CPU jobs, on made-up codes with known answers
unset S382_STEPS S382_EVERY; export S382_SIDE=2 S382_THREADS=4 S382_WIDE=8 S364_PEOPLE=68
BIAS=$D/stage371:$D/stage344:$D/stage339:$D/stage328:$D/stage331:$D/stage323:$D/stage318:$D/stage305:$D/stage304/quick:$D/stage281:$D/stage260:$D/stage251:$D/stage187:$D/stage208:$D/stage90:$D
READ=$H:$D/stage364:$D/stage355:$D/stage345:$D/stage343:$D/stage340:$D/stage330:$D/stage317:$D/stage305:$D/stage281:$D/stage260:$D/stage222:$D/stage251:$D/stage187:$D/stage288:$D/stage90:$D:out/regional_pilot_20261028/shim:.
sed -i 's/PEOPLE, NEW_PEOPLE, CHUNKS, OLD_CHUNKS = (48, 69, 68, 68), 982, 272/PEOPLE, NEW_PEOPLE, CHUNKS, OLD_CHUNKS = (48, 69, 68, 68), 194, 64/' "$D/stage371/all371.py"; grep -q "194, 64" "$D/stage371/all371.py" || { echo "the trial's change did not take"; exit 1; }
mkdir -p "$W/bin"; printf '#!/bin/bash\ncase "$1" in *bias382.py) exec %s %s/world382.py driver "$@" ;; esac\nexec %s "$@"\n' "$(which python)" "$H" "$(which python)" > "$W/bin/python"; chmod +x "$W/bin/python"
score() { PATH=$W/bin:$PATH bash "$H/job_score382.sh" "$1" 2>&1; }
mkdir -p "$W/aside"; mv "$O" "$W/aside/trained"; mv "$A/stage364" "$W/aside/partner"
for world in better none worse; do
    mkdir -p "$O"; PYTHONPATH=$D/stage355:$D/stage343:$D/stage340:$D/stage330:$D/stage317:$D/stage288:$BIAS:out/regional_pilot_20261028/shim:. python "$H/world382.py" make "$A" $world > "$W/make_$world.log" 2>&1 || { tail -n 3 "$W/make_$world.log"; bad=1; }
    cp "$C"/stage382/{bias382.py,job_score382.sh} "$H/"
    python - "$H/bias382.py" "$A" "$D/stage371/all371.py" <<'P'
import hashlib, re, sys
from pathlib import Path
f, adni, all371 = map(Path, sys.argv[1:]); sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()[:12]
text = f.read_text()
new = "SHAS = " + repr({k: tuple(sha(adni / f"stage364/exports/{k}_32_s{s}_step20000.npz") for s in (1, 2, 3)) for k in ("con", "ae")})
text, n = re.subn(r"^SHAS = \{.*?\}", lambda _: new, text, flags=re.M); assert n == 1; f.write_text(text)
s = all371.read_text(); m = re.search(r'"Se": \[.*?\]\],?|"Se": \[.*', s)
for seed, file in zip((42, 1, 2), ("s42", "s1", "s2")):
    p = adni / f"stage333/exports/adni_n4_96_codebatch_predict0_c512_20k_j1p5_aeenc_scanonly_{file}_step20000.npz"
    s, n = re.subn(rf'(\({seed}, ")[0-9a-f]{{12}}(")', lambda q: q[1] + sha(p) + q[2], s, count=1); assert n == 1
all371.write_text(s)
P
    for f in stage382/bias382.py stage371/all371.py; do repin job_score382.sh $f; done
    python - "$H/job_score382.sh" "$D" "$A" <<'P'
import hashlib, re, sys
from pathlib import Path
job, D, A = map(Path, sys.argv[1:]); text = job.read_text()
for path, old in set(re.findall(r"((?:adni/|stage)[\w./]+):([0-9a-f]{12})", text)):  # real tables: a made-up file in their place; code: must be the cluster's
    real = D / path
    if not real.exists() and path.startswith("adni/"): real.parent.mkdir(parents=True, exist_ok=True); real.write_text("made-up\n")
    now = hashlib.sha256(real.read_bytes()).hexdigest()[:12]
    if path.startswith("adni/"): text = text.replace(f"{path}:{old}", f"{path}:{now}")
    elif now != old: print("ANOTHER FILE THAN THE JOB NAMES:", path, now, old)
parts = hashlib.sha256(b"".join((A / f"stage371/parts/bias_Se_side_{i}.npz").read_bytes() for i in range(18))).hexdigest()[:12]
text, n = re.subn(r"\| cut -c1-12\)\" = [0-9a-f]{12} \]", f"| cut -c1-12)\" = {parts} ]", text); assert n == 1; job.write_text(text)
P
    # stage 364's saved one-scan reads, by its own program
    mkdir -p "$A/stage364/parts"
    for t in con_32_s1 con_32_s2 con_32_s3 ae_32_s1 ae_32_s2 ae_32_s3; do OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 PYTHONPATH=$READ python "$D/stage364/score364.py" read "$A/stage364/parts/$t.npz" $t --adni "$A" > "$W/read364_$world.log" 2>&1 || { tail -n 2 "$W/read364_$world.log"; bad=1; }; done
    expect "$(score late)" "is not done: no new run is read before all three are"
    for s in 1 2 3; do echo made > "$O/DONE_swap_32_s$s"; done
    expect "$(score late)" "the early part is not done"
    said=$(score early); expect "$said" "JOB DONE early"; grep -qE '0\.[0-9]{3}' <<< "$said" && { echo "WRONG: the early job shows a number"; bad=1; }
    said=$(score late); expect "$said" "JOB DONE late"
    cat "$O/amount.txt" "$O/bias.txt" "$O/logs/recount.log"
    case $world in better) q1="THE SWAP HELPS" q2="contrastive with swaps leaves less" ;; none) q1="" q2="NO DIFFERENCE THAT COUNTS" ;; worse) q1="THE SWAP HURTS" q2="contrastive with swaps leaves more" ;; esac
    expect "$(grep '^QUESTION 1' "$O/amount.txt")" "$q1"; expect "$(grep '^QUESTION 2' "$O/bias.txt")" "$q2"
    if [ $world = better ]; then  # every gate can stop it, and then no result has a name
        again() { mkdir -p "$W/aside/r$RANDOM$RANDOM"; for f in "$O"/{amount,bias}.* "$O/DONE_late"; do [ -e "$f" ] && mv "$f" "$W/aside/r"*/ 2> /dev/null; mv "$f" "$W/aside/" 2> /dev/null; done; [ ! -e "$O/amount.txt" ] && [ ! -e "$O/bias.txt" ]; }
        nudge() { python -c "import sys, numpy as np
z = dict(np.load(sys.argv[1])); z[sys.argv[2]] = z[sys.argv[2]].copy(); z[sys.argv[2]].flat[int(sys.argv[3])] += 1e-4; np.savez(sys.argv[1], **z)" "$@"; }
        blocked() { [ ! -e "$O/amount.txt" ] && [ ! -e "$O/bias.txt" ] || { echo "WRONG: a result was named"; bad=1; }; }
        again; cp "$A/stage364/parts/con_32_s2.npz" "$W/p.npz"; nudge "$A/stage364/parts/con_32_s2.npz" r 0; said=$(score late); expect "$said" "gate 5"; expect "$said" "a gate does not pass"; blocked; cp "$W/p.npz" "$A/stage364/parts/con_32_s2.npz"
        again; cp "$O/parts/bias_Se_side_3.npz" "$W/p.npz"; nudge "$O/parts/bias_Se_side_3.npz" bias 0; said=$(score late); expect "$said" "gate 6"; blocked; cp "$W/p.npz" "$O/parts/bias_Se_side_3.npz"
        again; cp "$O/parts/read_swap_32_s1.npz" "$W/p.npz"; python -c "import sys, numpy as np
z = dict(np.load(sys.argv[1])); r = z['r'].copy(); r[-1, 2, 0] += 1e-4; z['r'] = r; np.savez(sys.argv[1], **z)" "$O/parts/read_swap_32_s1.npz"; expect "$(score late)" "GATE 7.*RECOUNT DISAGREES"; blocked; cp "$W/p.npz" "$O/parts/read_swap_32_s1.npz"
        again; cp "$O/curves/swap_32_s2.json" "$W/c.json"; sed -i 's/"last": 0.3/"last": 1.9/' "$O/curves/swap_32_s2.json"; expect "$(score late)" "gate 4"; blocked; cp "$W/c.json" "$O/curves/swap_32_s2.json"
        cp "$O/exports/swap_32_s2_step20000.npz" "$W/e.npz"; cp "$O/exports/swap_32_s1_step20000.npz" "$O/exports/swap_32_s2_step20000.npz"; expect "$(score late)" "GATE 6"; blocked; cp "$W/e.npz" "$O/exports/swap_32_s2_step20000.npz"
        expect "$(score late)" "JOB DONE late"
    fi
    mv "$O" "$W/aside/$world"; for s in 364 371 333; do mv "$A/stage$s" "$W/aside/${world}_$s"; done
done
[ $bad = 0 ] && echo "MOCK 382 PASSES" || echo "MOCK 382 FAILS"
