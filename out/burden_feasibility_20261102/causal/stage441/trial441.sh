#!/bin/bash
# Stage 441's rehearsal: the job as it will be sent, whole, in a made-up checkout, in each made-up world; then the job on spoilt inputs.   bash trial441.sh WORK   (WORK: a new folder under /data/natalia/stage441_trial)
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); W=$1; [ ! -e "$W" ] || { echo "$W exists"; exit 1; }; mkdir -p "$W"; bad=0
export PATH=/home/ng24/miniconda3/envs/monai_env/bin:$PATH S441_JOBS=${S441_JOBS:-4}
fixed() { # ROOT: the checksums of this made-up checkout, in the real list's order
    local f x
    while read -r f _; do echo "$f $(sha256sum "$1/$f" | cut -c1-64)"; done < "$HERE/fixed.txt" > "$1/stage441/fixed.txt"
    for x in T_a_s42 T_a_s1 T_b_s42 T_b_s1 AE_a_s42 AE_a_s1 AE_b_s42 AE_b_s1; do f=adni/stage438/exports/$x.npz; echo "$f $(sha256sum "$1/$f" | cut -c1-64)"; done > "$1/stage441/exports.txt"
}
for world in clean harmless harmful; do
    [ "$(awk '/MemAvailable/ {print int($2 / 1048576)}' /proc/meminfo)" -ge 8 ] || { echo "less than 8 GB of memory free: stop"; exit 1; }
    R=$W/$world/out/burden_feasibility_20261102; mkdir -p "$R"/{stage441,stage386,stage222}
    cp "$HERE"/{RULES.md,RULES_ADD.md,mem441.py,second441.py,job441.sh} "$R/stage441/"; cp "$HERE"/../stage386/{ways386.py,combine386.py,measures371.json} "$R/stage386/"; cp "$HERE"/../stage222/{memorisation.py,seed_stability.py} "$R/stage222/"
    OMP_NUM_THREADS=4 PYTHONPATH=$HERE/../stage386 python "$HERE/world441.py" "$R/adni" $world || exit 1
    fixed "$R"; s=$SECONDS; bash "$R/stage441/job441.sh" > "$W/$world.log" 2>&1
    echo "##### $world ($((SECONDS - s)) s)"; sed 's/^20[0-9-]* [0-9:]* /  /; s/on [^ ]*;/on this PC;/' "$W/$world.log" | cut -c1-200; [ -s "$R/adni/stage441/rule.txt" ] && cat "$R/adni/stage441/rule.txt"
    python - "$R/adni/stage441" $world <<'END' || bad=1
import json, sys
d, kind = json.load(open(sys.argv[1] + "/rule.json")), sys.argv[2]
word, ok = {k: v["word"] for k, v in d["answer"].items()}, True
hides, does = "MEMORISING HIDES PART OF THE LEAD", {f"{s}; {m}": min(d["drops"][f"{s}; {m}"]["own"]) for s in "Pab" for m in ("T", "AE")}
want = {"AE does not memorise": max(v for k, v in does.items() if "AE" in k) < .08}
want |= {"harm found": set(word.values()) == {hides}} if kind == "harmful" else {"no false harm": hides not in word.values()}
want |= {"T does not memorise": max(v for k, v in does.items() if "AE" not in k) < .08} if kind == "clean" else {"T memorises": min(v for k, v in does.items() if "AE" not in k) >= .08}
for k, v in want.items(): print("OK  " if v else "FAIL", k); ok &= v
print("WORLD", kind, "RIGHT" if ok else "WRONG"); sys.exit(not ok)
END
done
echo "##### spoilt inputs: the job must stop"
R=$W/clean/out/burden_feasibility_20261102; A=$R/adni; mv "$A/stage441" "$A/stage441_whole"
try() { # WORDS WHAT
    local last; last=$(bash "$R/stage441/job441.sh" 2>&1 | tail -n 1); echo "  $2: $(cut -d' ' -f3- <<< "$last" | cut -c1-220)"; [[ $last == *"JOB FAILED"*"$1"* ]] || { echo "NOT AS IT SHOULD BE"; bad=1; }; rm -rf "$A/stage441"
}
keep() { cp "$1" "$W/kept"; }; back() { cp "$W/kept" "$1"; fixed "$R"; }
f=$A/stage438/exports/T_a_s42.npz; keep "$f"; echo x >> "$f"; try "not the checked file" "a code changed after its checksum"
cp "$A/stage438/exports/T_b_s42.npz" "$f"; fixed "$R"; try "other training people than its split's list" "split b's code under split a's name"; back "$f"
f=$A/stage418n2/a/local/people.npz; keep "$f"
python - "$f" "$A/stage418n2/b/local/people.npz" "$A/stage384/local/people.npz" <<'END'
import sys, numpy as np
d = dict(np.load(sys.argv[1])); d["held"] = np.load(sys.argv[3])["held"]; np.savez(sys.argv[1], **d)
END
fixed "$R"; try "in two groups" "split a's group is the paper's"; back "$f"
f=$A/stage440/read.json; keep "$f"
python - "$f" <<'END'
import json, sys
d = json.load(open(sys.argv[1])); d["r2"]["T|42|side|N"][0] += 1e-5; json.dump(d, open(sys.argv[1], "w"))
END
fixed "$R"; mkdir -p "$A/stage441/logs"; cp "$A/stage441_whole/memorise.json" "$A/stage441/"; try "a gate failed" "stage 440's N readings .00001 away"; back "$f"
sed -i '$d' "$R/stage441/exports.txt"; try "not whole" "seven codes on the list"; fixed "$R"
mkdir -p "$A/stage441"; cp -r "$A/stage441_whole/." "$A/stage441/"; echo "made up 101_S_9001" > "$A/stage441/logs/read.log"; try "holds a subject ID" "an ID in a log"
echo "##### the rules' words near their lines"
PYTHONPATH=$HERE python - <<'END' || bad=1
from mem441 import word_of
hides, does, cannot = "MEMORISING HIDES PART OF THE LEAD", "IT DOES NOT, BY THIS ROUTE", "CANNOT TELL"
for e, each, want in (([.0101, .0001, .02], [.015, .005], hides), ([.0101, .0001, .02], [.021, -.001], cannot), ([.0101, -.0001, .02], [.01, .01], cannot), ([.0099, .0001, .02], [.01, .01], cannot),
                      ([.005, .0001, .0099], [.005, .005], does), ([.005, -.005, .0101], [.005, .005], cannot), ([-.02, -.03, -.01], [-.02, -.02], does)):
    print("OK  " if word_of(e, each) == want else "FAIL", e, each, want); assert word_of(e, each) == want
END
[ $bad = 0 ] && echo "TRIAL 441 PASSES" || echo "TRIAL 441 FAILS"
