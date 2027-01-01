#!/bin/bash
# Stage 492's own job scripts on made-up people, in a made-up checkout on the lab PC. No real data.
#   bash trial492.sh new WORK WORLD     a new folder: the world (world492.py), then parts A and B, part B from codes that are there (its export: trial492_export.py)
#   bash trial492.sh spoil WORK         one planted fault after another in a finished folder; each has to be refused for the right reason
# S492_JOBS: how many processes (8). S492_FULL=1: as many people as in the study.
set -uo pipefail
S=$(cd "$(dirname "$0")" && pwd) C=$(cd "$(dirname "$0")/.." && pwd) D=out/burden_feasibility_20261102 WHAT=$1 W=$2; M=$W/checkout; R=$M/$D; A=$R/adni H=$R/stage492
BASE=/data/natalia/stage481_trial/two/checkout; export S492_JOBS=${S492_JOBS:-8}
source "$S/env492.sh"; HERE=$PYTHONPATH
echo 600 > /proc/self/oom_score_adj
export S492_TRIAL=1 S425_STUDIES=3; [ -n "${S492_FULL:-}" ] || export S409_TRAIN=560 S476_TRIAL=1
seal() { # the lists of checksums for the made-up files, as the real ones are for the real files
    for x in "" b; do (cd "$A" && awk '{print $2}' "$S/inputs492$x.sha256" | while read -r f; do [ -e "$f" ] && sha256sum "$f"; done) > "$H/inputs492$x.sha256"; done
    (cd "$H" && sha256sum RULES.md inputs492.sha256 inputs492b.sha256 *.py *.sh > frozen.sha256)
}
job() { (unset PYTHONPATH; export PATH=$W/bin:$PATH S492_EXPORTED=1; bash "$H/$1.sh" 2>&1 | cut -c1-330); }

if [ "$WHAT" = new ]; then
    [ ! -e "$W/checkout" ] || { echo "$W/checkout exists"; exit 1; }
    mkdir -p "$W/bin" "$R" "$H" "$M/out/regional_pilot_20261028"; printf '#!/bin/bash\nexec %s "$@"\n' "$PY" > "$W/bin/python"; chmod +x "$W/bin/python"
    for x in data eval models training utils; do ln -s "$(readlink -f "$BASE/$x")" "$M/$x"; done
    cp -rs "$BASE/out/regional_pilot_20261028/shim" "$M/out/regional_pilot_20261028/"
    for x in "$BASE/$D"/*; do case "${x##*/}" in adni | stage492 | stage418u | stage425 | stage431c | stage463 | stage460 | reference) ;; *) cp -rs "$x" "$R/" ;; esac; done
    mkdir -p "$R"/{stage418u,stage431c}; cp "$C"/stage418/after/*.{py,json,sh,sha256,md} "$R/stage418u/"; cp "$C/stage431/third/score431.py" "$R/stage431c/"
    mkdir "$R/stage425"; cp "$C"/stage425/*.{py,json} "$R/stage425/"; mkdir -p "$R/stage384"; cp --remove-destination "$C/stage384/export384.py" "$R/stage384/"
    cp "$S"/*.py "$S"/*.sh "$S"/RULES.md "$H/"
    (cd "$S" && JOBS=$S492_JOBS "$PY" world492.py "$A" "$3") > "$W/world.log" 2>&1 || { tail -n 3 "$W/world.log"; exit 1; }
    seal; SECONDS=0
    job job492; echo "part A: $SECONDS s"; SECONDS=0
    job job492b; echo "part B: $SECONDS s"
    echo; head -n 9 "$A/stage492/answer.txt" | cut -c1-260; cat "$A/stage492/recount.txt" | tail -n 3 | cut -c1-200
    echo; head -n 3 "$A/stage492b/answer.txt" | cut -c1-260; tail -n 2 "$A/stage492b/logs/recount.log"
    echo "TRIAL DONE $3"; exit 0
fi

[ -s "$A/stage492/recount.txt" ] || { echo "no finished rehearsal in $W"; exit 1; }
bad=0
fault() { # NAME WORDS PART FILES CHANGE: keeps the files, plants the fault, runs the part, puts everything back
    local name=$1 words=$2 part=$3 files=$4 O said; O=$A/stage492; [ "$part" = job492 ] || O=$A/stage492b
    rm -rf "$W/kept"; mkdir "$W/kept"; for f in $files; do mkdir -p "$W/kept/$(dirname "$f")"; cp -a "$A/$f" "$W/kept/$f"; done; cp -a "$H" "$W/kept/stage492_programs"
    mv "$O/logs" "$W/kept/logs"; mkdir "$O/logs"; for x in ${KEEP:-}; do touch "$O/logs/$x.done"; cp "$W/kept/logs/$x.log" "$O/logs/"; done
    eval "$5"; [ "${SEAL:-1}" = 0 ] || seal
    said=$(job "$part" | tail -n 2 | cut -c1-230 | tr '\n' ' ')
    for f in $files; do rm -rf "${A:?}/$f"; cp -a "$W/kept/$f" "$A/$f"; done; rm -rf "$H"; cp -a "$W/kept/stage492_programs" "$H"; rm -rf "$O/logs"; mv "$W/kept/logs" "$O/logs"
    case "$said" in *"$words"*"${END:-JOB FAILED}"* | *"${END:-JOB FAILED}"*"$words"*) echo "PASS: $name: $said" ;; *) echo "WRONG: $name: $said"; bad=1 ;; esac
}
change() { (cd "$A" && PYTHONPATH=$HERE "$PY" - "$@"); }
SPLIT='import sys, numpy as np
f = sys.argv[1]; d = dict(np.load(f, allow_pickle=True)); r = np.random.default_rng(7)
'
P=stage330/joined/F16_s Q=stage305/joined/R512_s RUN=runs/adni_n4_96_codebatch_predict0_aimalign481_c512_20k_j1p5_aeenc_scanonly_s
fault "a changed program" "a program of stage492 changed" job492 "" 'echo "# x" >> "$H/score492.py"; SEAL=0'; SEAL=1
fault "a changed input" "an input changed" job492 ${P}1.npz 'echo >> "$A/${P}1.npz"; SEAL=0'; SEAL=1
fault "people in another order" "other people, or another order" job492 ${P}42.npz 'change ${P}42.npz <<< "$SPLIT"'"'"'i = r.permutation(len(d["ids_val"])); d["ids_val"], d["code_val"] = d["ids_val"][i], d["code_val"][:, i]; np.savez(f, **d)'"'"
fault "rows exchanged under the right names" "rows are not the people of its names" job492 ${Q}2.npz 'change ${Q}2.npz <<< "$SPLIT"'"'"'
for s in ("train", "val", "test"): d["code_" + s] = d["code_" + s][:, r.permutation(d["code_" + s].shape[1])]
np.savez(f, **d)'"'"
fault "one code for both scan types" "one code for both scan types" job492 ${P}2.npz 'change ${P}2.npz <<< "$SPLIT"'"'"'
for s in ("train", "val", "test"): d["code_" + s][1] = d["code_" + s][0]
np.savez(f, **d)'"'"
fault "the same regions twice" "are one network" job492 ${P}1.npz 'cp "$A/${P}42.npz" "$A/${P}1.npz"'
fault "the weights of another copy" "are not the ones that were scored" job492 ${RUN}2/model_20000.pt 'cp "$A/${RUN}1/model_20000.pt" "$A/${RUN}2/model_20000.pt"'
KEEP="score492_codes score492_pieces recount492_count" fault "an old reading that differs" "comes out differently" job492 stage486/local/trips/said_0.npz 'change stage486/local/trips/said_0.npz <<< "$SPLIT"'"'"'d["side|read"] = d["side|read"] + .001; np.savez(f, **d)'"'"
KEEP="score492_codes score492_pieces recount492_count" fault "an old reading by the other scan type's reader that differs" "comes out differently" job492 stage486/local/trips/said_0.npz 'change stage486/local/trips/said_0.npz <<< "$SPLIT"'"'"'d["swap|T1 to FLAIR"] = d["swap|T1 to FLAIR"] + .001; np.savez(f, **d)'"'"
KEEP="score492_codes score492_pieces recount492_count" fault "a piece of the first program that differs" "second program does not agree" job492 "stage492/local/trips/NP42_0.npz stage492/answer.json stage492/answer.txt stage492/recount.txt" \
    'change stage492/local/trips/NP42_0.npz <<< "$SPLIT"'"'"'d["side|read"] = d["side|read"] + .01; np.savez(f, **d)'"'"
KEEP="score492_codes score492_pieces recount492_count" fault "the other scan type's reader differs in one piece" "second program does not agree" job492 "stage492/local/trips/NQ1_1.npz stage492/answer.json stage492/answer.txt stage492/recount.txt" \
    'change stage492/local/trips/NQ1_1.npz <<< "$SPLIT"'"'"'d["swap|read"] = d["swap|read"] + .01; np.savez(f, **d)'"'"
KEEP=asked fault "part B: rows exchanged under the right numbers" "rows are not" job492b stage492b/codes/k42.npz 'change stage492b/codes/k42.npz <<< "$SPLIT"'"'"'d["code"] = d["code"][:, r.permutation(d["code"].shape[1])]; np.savez(f, **d)'"'"
KEEP=asked fault "part B: regions in another order" "numbers in another order" job492b stage425/codes/r1.npz 'change stage425/codes/r1.npz <<< "$SPLIT"'"'"'d["code"] = np.roll(d["code"], 32, 2); np.savez(f, **d)'"'"
END="JOB DONE" KEEP="codes pieces answer recount" fault "part B: another formula for the numbers asked for" "are left out" job492b "stage481/local/set_asked.npz stage492b/asked.json stage492b/local/set_E0.npz" 'change stage481/local/set_asked.npz <<< "$SPLIT"'"'"'d["t1"] = d["t1"][::-1]; np.savez(f, **d)'"'"
KEEP="asked codes pieces recount" fault "part B: an old reading that differs" "come back only within" job492b stage460/parts/p2.npz 'change stage460/parts/p2.npz <<< "$SPLIT"'"'"'d["all"] = d["all"] + .002; np.savez(f, **d)'"'"
said=$(unset PYTHONPATH S492_TRIAL; export PATH=$W/bin:$PATH; bash "$H/job492.sh" 2>&1 | tail -n 1); case "$said" in *"a setting of the tests is on"*) echo "PASS: the tests' settings are refused in a real run" ;; *) echo "WRONG: tests' settings: $said"; bad=1 ;; esac
[ $bad = 0 ] && echo "ALL FAULTS REFUSED" || echo "SOMETHING IS WRONG"
