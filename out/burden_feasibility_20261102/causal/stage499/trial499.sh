#!/bin/bash
# Stage 499's own job on made-up people, in a made-up checkout on the lab PC. No real data.
#   bash trial499.sh new WORK WORLD SCANNERS     a new folder: the world (world499.py), then the job from start to end
#   bash trial499.sh words WORK WORLD SCANNERS   the same without the second program
#   bash trial499.sh spoil WORK                  one planted fault after another in a finished folder; each has to be refused for the right reason
# S499_JOBS: how many processes (4). S499_FULL=1: as many people as in the study.
set -uo pipefail
S=$(cd "$(dirname "$0")" && pwd) C=$(cd "$(dirname "$0")/.." && pwd) D=out/burden_feasibility_20261102 WHAT=$1 W=$2; M=$W/checkout; R=$M/$D; A=$R/adni H=$R/stage499 O=$R/adni/stage499
BASE=/data/natalia/stage481_trial/two/checkout; export S499_JOBS=${S499_JOBS:-4} S499_TRIAL=1
source "$S/env499.sh"; HERE=$PYTHONPATH
echo 600 > /proc/self/oom_score_adj; renice -n 10 $$ > /dev/null
[ -n "${S499_FULL:-}" ] || export S499_SMALL=1 S409_TRAIN=560 S476_TRIAL=1
seal() { # the lists of checksums for the made-up files, as the real ones are for the real files
    (cd "$A" && awk '{print $2}' "$S/inputs499.sha256" | while read -r f; do sha256sum "$f"; done) > "$H/inputs499.sha256"
    (cd "$H" && sha256sum RULES.md inputs499.sha256 score499.py recount499.py job499.sh start499.sh > frozen.sha256)
}
job() { (unset PYTHONPATH; export PATH=$W/bin:$PATH; bash "$H/job499.sh" 2>&1 | cut -c1-600); }

if [ "$WHAT" = new ] || [ "$WHAT" = words ]; then
    [ ! -e "$W/checkout" ] || { echo "$W/checkout exists"; exit 1; }
    mkdir -p "$W/bin" "$R" "$H" "$M/out/regional_pilot_20261028"; printf '#!/bin/bash\nexec %s "$@"\n' "$PY" > "$W/bin/python"; chmod +x "$W/bin/python"
    for x in data eval models training utils; do ln -s "$(readlink -f "$BASE/$x")" "$M/$x"; done
    cp -rs "$BASE/out/regional_pilot_20261028/shim" "$M/out/regional_pilot_20261028/"
    for x in "$BASE/$D"/*; do case "${x##*/}" in adni | stage492 | stage418u | stage425 | stage431c | stage463 | stage460 | reference) ;; *) cp -rs "$x" "$R/" ;; esac; done
    mkdir -p "$R"/{stage418u,stage431c,stage425,stage384,stage492}; cp "$C"/stage418/after/*.{py,json,sh,sha256,md} "$R/stage418u/"; cp "$C/stage431/third/score431.py" "$R/stage431c/"
    cp "$C"/stage425/*.{py,json} "$R/stage425/"; cp --remove-destination "$C/stage384/export384.py" "$R/stage384/"
    (cd "$C/stage492" && cp frozen.sha256 $(awk '{print $2}' frozen.sha256) "$R/stage492/")
    cp "$S"/{RULES.md,score499.py,recount499.py,job499.sh,start499.sh} "$H/"
    (cd "$S" && "$PY" world499.py "$A" "$3" "$4") > "$W/world.log" 2>&1 || { tail -n 3 "$W/world.log"; exit 1; }
    [ "$WHAT" = new ] || sed -i '/^piece recount /d; /RECOUNT AGREES/d' "$H/job499.sh"
    seal; SECONDS=0; job; echo "the job: $SECONDS s"
    echo; head -n 14 "$O/answer.txt" | cut -c1-420; [ "$WHAT" = words ] || tail -n 6 "$O/logs/recount.log" | cut -c1-400
    "$PY" -c "import sys, json; sys.path.insert(0, '$S'); import world499 as w; said, right = json.load(open('$O/answer.json'))['words']['1'], w.RIGHT.get('$3'); print('TRIAL DONE $3 $4: the main word is', said + ',', 'right' if said == right else 'WRONG' if right else 'no single right word')"; exit 0
fi

[ -s "$O/logs/recount.log" ] || { echo "no finished rehearsal in $W"; exit 1; }
bad=0
fault() { # NAME WORDS FILES CHANGE: keeps the files, plants the fault, runs the job, puts everything back. KEEP: steps that count as done
    local name=$1 words=$2 files=$3 said
    rm -rf "$W/kept"; mkdir "$W/kept"; for f in $files; do mkdir -p "$W/kept/$(dirname "$f")"; cp -aL "$A/$f" "$W/kept/$f"; done; cp -a "$H" "$W/kept/programs"
    mv "$O/logs" "$W/kept/logs"; mkdir "$O/logs"; for x in ${KEEP:-}; do touch "$O/logs/$x.done"; cp "$W/kept/logs/$x.log" "$O/logs/"; done
    eval "$4"; [ "${SEAL:-1}" = 0 ] || seal
    said=$(job | tail -n 2 | cut -c1-420 | tr '\n' ' ')
    for f in $files; do cp -a "$W/kept/$f" "$A/$f"; done; rm -rf "$H"; cp -a "$W/kept/programs" "$H"; rm -rf "$O/logs"; mv "$W/kept/logs" "$O/logs"
    case "$said" in *"$words"*"JOB FAILED"* | *"JOB FAILED"*"$words"*) echo "PASS: $name: $said" ;; *) echo "WRONG: $name: $said"; bad=1 ;; esac
}
change() { (cd "$A" && PYTHONPATH=$HERE "$PY" - "$@"); }
OPEN='import sys, numpy as np
f = sys.argv[1]; d = dict(np.load(f, allow_pickle=True)); r = np.random.default_rng(7)
'
ALL="gate strength pieces" OUT="stage499/answer.json stage499/answer.txt"
SEAL=0 fault "a changed program" "a program of stage499 changed" "" 'echo "# x" >> "$H/score499.py"'
SEAL=0 fault "a changed program of stage 492" "a program of stage492 changed" "" 'cp "$R/stage492/other492.py" "$W/kept/"; echo "# x" >> "$R/stage492/other492.py"'; cp "$W/kept/other492.py" "$R/stage492/other492.py" 2> /dev/null || cp "$C/stage492/other492.py" "$R/stage492/"
SEAL=0 fault "a changed input" "an input changed" stage492b/local/set_NP1.npz 'echo >> "$A/stage492b/local/set_NP1.npz"'
KEEP=$ALL fault "part B's saved number differs" "come out differently" stage492b/local/parts/NN2.npz 'change stage492b/local/parts/NN2.npz <<< "$OPEN"'"'"'d["agree"] = d["agree"] + .001; np.savez(f, **d)'"'"
KEEP=$ALL fault "part B met other people" "met other people" stage492b/local/parts/U1.npz 'change stage492b/local/parts/U1.npz <<< "$OPEN"'"'"'d["met"] = "others"; np.savez(f, **d)'"'"
KEEP=$ALL fault "a piece after the step differs in the other scan type's reader" "second program does not agree" "stage499/local/pieces/NP42_0.1.npz $OUT" 'change stage499/local/pieces/NP42_0.1.npz <<< "$OPEN"'"'"'d["other|both kinds"] = d["other|both kinds"] + .01; np.savez(f, **d)'"'"
KEEP="gate pieces" fault "another strength" "second program does not agree" "stage499/strength.json $OUT" 'sed -i "s/\"trips\": [0-9.]*/\"trips\": 3.3/" "$A/stage499/strength.json"; touch "$O/logs/strength.done"'
fault "ADNI's measures need detail that one scan type shows alone" "GATE ON ADNI" "stage492/local/people.npz stage499/gate.json" 'cp "$A/stage418u/local/people_one.npz" "$A/stage492/local/people.npz"'
fault "the pairs of ADNI's people exchanged" "not the codes and people of stage 492" "stage492/local/set_NP42.npz stage499/gate.json" 'change stage492/local/set_NP42.npz <<< "$OPEN"'"'"'d["flair"] = d["flair"][r.permutation(len(d["flair"]))]; np.savez(f, **d)'"'"
KEEP=$ALL fault "the gate on ADNI said another number" "second program does not agree" "stage499/gate.json $OUT" 'sed -i "0,/\"other|both kinds\": 0\.[0-9]*/s//\"other|both kinds\": 0.9/" "$A/stage499/gate.json"'
rm -rf "$W/pieces"; mv "$O/local/pieces" "$W/pieces"   # here the pieces are made again
KEEP=gate fault "ADNI's numbers in another order than the new people's" "second program does not agree" "stage492/local/set_NP1.npz stage499/strength.json $OUT" 'change stage492/local/set_NP1.npz <<< "$OPEN"'"'"'d["t1"], d["flair"] = np.roll(d["t1"], 40, 1), np.roll(d["flair"], 40, 1); np.savez(f, **d)'"'"
rm -rf "$O/local/pieces"; mv "$W/pieces" "$O/local/pieces"
said=$(unset PYTHONPATH S499_TRIAL; export PATH=$W/bin:$PATH; bash "$H/job499.sh" 2>&1 | tail -n 1); case "$said" in *"a setting of the tests is on"*) echo "PASS: the tests' settings are refused in a real run" ;; *) echo "WRONG: tests' settings: $said"; bad=1 ;; esac
[ $bad = 0 ] && echo "ALL FAULTS REFUSED" || echo "SOMETHING IS WRONG"
