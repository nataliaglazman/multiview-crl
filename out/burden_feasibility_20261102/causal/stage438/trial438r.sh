#!/bin/bash
# Stage 438: the reading job itself on made-up people (world438r.py): three worlds, a missing copy, signs that differ, bias that does not follow, gate G5, and the refusals.   bash trial438r.sh WORK   (WORK: a new folder; LEAD=, SMALL=, NONE=: the stage folder of an earlier trial of that world, whose pieces are taken over if every code in it is the same to the last byte; WORLDS="lead small": these worlds only, not the cases after them)
# Nothing is deleted: what a case must do without is moved to WORK/aside.
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); W=$1; [ ! -e "$W" ] || { echo "$W exists"; exit 1; }; [[ $W == /data/natalia/stage438_trial/* ]] || exit 1; mkdir -p "$W"/{bin,out,checkout,aside}
SRC=/data/natalia/stage384_trial/r1/checkout; D=out/burden_feasibility_20261102; PY=/home/ng24/miniconda3/envs/monai_env/bin/python J=${JOBS:-5}
(cd "$SRC" && tar cf - --exclude="$D/adni" .) | tar xf - -C "$W/checkout"; cd "$W/checkout" || exit 1
export A=$D/adni H=$D/stage438 D PYTHONDONTWRITEBYTECODE=1 PYTHONWARNINGS=ignore OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
O=$A/stage438 count=0
away() { local x; count=$((count + 1)); mkdir -p "$W/aside/$count"; for x in "$@"; do [ ! -e "$x" ] || mv "$x" "$W/aside/$count/"; done; }
mkdir -p "$A/stage384/local" "$H" "$D/stage418k" "$D/stage424_faint"; cp "$SRC/$A/stage384/local/people.npz" "$A/stage384/local/"
for x in bank_n4_64 stage105 stage115 stage138 stage212; do cp -r "$SRC/$A/$x" "$A/"; done
cp "$HERE"/{RULES.md,RULES_ADD.md,read438.py,inner438.py,saved438.txt,world438r.py} "$H/"
for f in $(cut -d" " -f1 "$HERE/inner438.txt" | grep -v ^adni); do mkdir -p "$D/$(dirname $f)"; cp "$HERE/../$f" "$D/$f"; done; cp "$HERE"/../stage424_faint/{faint424.py,groups419.json} "$D/stage424_faint/"; cp "$HERE/../stage418/levels_real418.py" "$D/stage418k/"
printf '#!/bin/bash\ncase "$1" in */read438.py | */inner438.py) exec %s %s/world438r.py driver "$@" ;; esac\nexec %s "$@"\n' "$PY" "$H" "$PY" > ../bin/python; chmod +x ../bin/python; export PATH=$PWD/../bin:$PATH
P=$(eval "echo $(sed -n 's/^export PYTHONPATH=//p' "$HERE/job_read438.sh")")
bad=0
sums() { # the job script with the checksums of the made-up files
    cp "$HERE/job_read438.sh" "$H/"; $PY - "$D" "$J" "$HERE" <<'END'
import hashlib, re, sys
from pathlib import Path
D, J, HERE = sys.argv[1:]; D = Path(D); sha = lambda f: hashlib.sha256(Path(f).read_bytes()).hexdigest()[:12]
lines, code = [], []
for l in (Path(HERE) / "saved438.txt").read_text().splitlines():
    f = D / "adni" / l.split()[0]
    if not f.exists(): f.parent.mkdir(parents=True, exist_ok=True); f.write_text("made-up\n")
    lines.append(f"{l.split()[0]} {sha(f)}\n")
(D / "stage438/saved438.txt").write_text("".join(lines))
(D / "stage438/inner438.txt").write_text("".join(f"{l.split()[0]} {sha(D / l.split()[0])}\n" for l in (Path(HERE) / "inner438.txt").read_text().splitlines()))
def one(m):
    f = Path(m[1].replace("$A", str(D / "adni")).replace("$D", str(D)).replace("$H", str(D / "stage438")))
    if not f.exists() and "/adni/" in str(f): f.parent.mkdir(parents=True, exist_ok=True); f.write_text("made-up\n")
    now = sha(f) if f.exists() else "missing"
    if now != m[2] and "/adni/" not in str(f): code.append(f.name)
    return f"check {m[1]} {now}"
job = D / "stage438/job_read438.sh"
job.write_text(re.sub(r"^check (\S+) (\w+)$", one, job.read_text(), flags=re.M).replace("--jobs 14", f"--jobs {J}"))
print("code or lists that differ from the cluster's in this rehearsal:", code)
END
}
again_kept() { # the kept pieces again: links for the large files that no case changes, true copies of the rest (-P: the inner layer's links stay links, as in a pod that starts again)
    cp -rlP ../kept "$O"; find "$O" -type f \( -size -1024k -o -path "*/bias/T_*" -o -path "*/exports/*" \) -exec bash -c 'for f; do cp "$f" "$f.copy" && mv "$f.copy" "$f"; done' _ {} +
}
sum_of() { (cd ../kept && find . -type f | sort | xargs sha256sum | sha256sum); }
want() { grep -qF -- "$1" "$O/rule.txt" 2> /dev/null && echo "as it should be: $1" || { echo "NOT FOUND: $1"; bad=1; }; }
none() { grep -qF -- "$1" "$O/rule.txt" 2> /dev/null && { echo "SHOULD NOT BE THERE: $1"; bad=1; }; }
inner() { grep -qF -- "$1" "$O/inner.txt" 2> /dev/null && echo "inner layer, as it should be: $1" || { echo "NOT FOUND in inner.txt: $1"; bad=1; }; }
again() { bash "$H/job_read438.sh" | tail -n 1; } # its pieces are kept, as in a pod that starts again
head_of() { sed -n 1,9p "$O/rule.txt" | cut -c1-420; }
for world in ${WORLDS:-lead small none}; do
    echo "==== world $world"
    [ -d "$O" ] && mv "$O" "../before_$world"
    PYTHONPATH=$P $PY "$H/world438r.py" make "$A" $world "$D/stage418k/levels_real418.py" || exit 1
    if [ -d "../before_$world" ]; then # S, F and AE are the same codes in every world
        for s in a b; do mkdir -p "$O/$s"/{local,parts,bias,reads}; B=../before_$world/$s; cp "$B"/local/gram_{S,F,AE}* "$O/$s/local/"; cp "$B"/parts/all_{S,F,AE}_* "$O/$s/parts/"; cp "$B"/bias/{S,F,AE}_* "$O/$s/bias/"; cp "$B"/reads/{S,F,AE}[0-9]* "$O/$s/reads/"; done
    fi
    earlier=${world^^}; earlier=${!earlier:-}
    if [ -n "$earlier" ]; then
        same=1; for f in "$O"/exports/*.npz; do cmp -s "$f" "$earlier/exports/$(basename "$f")" || same=0; done
        if [ $same = 1 ]; then for s in a b; do for d in parts bias reads; do mkdir -p "$O/$s/$d"; cp "$earlier/$s/$d"/[!.]*.np? "$O/$s/$d/"; done; done; echo "the pieces of an earlier trial with the same $(ls "$O"/exports/*.npz | wc -l) codes are taken over"; else echo "other codes than in the earlier trial: everything is worked out again"; fi
    fi
    sums; SECONDS=0; bash "$H/job_read438.sh" | cut -c1-330; echo "$SECONDS s"; head_of
    want "MISSING COPIES: none: two copies of T and of AE on both splits"
    case $world in lead) want "ANSWER: LEAD CONFIRMED" ;; small) want "ANSWER: CONFIRMED IN PART"; want "reads less than .03 more" ;; none) want "ANSWER: NOT CONFIRMED" ;; esac
    inner "missing: none"; inner "8 mm layer; both scans"; grep -A 2 "^T against AE\|^lead inside" "$O/inner.txt" | cut -c1-250; cp "$O/inner.json" ../out/inner_$world.json
    cp "$O/rule.txt" ../out/$world.txt; cp "$O/result.json" ../out/$world.json
    [ $world = lead ] && cp -r "$O" ../kept && KEPT=$(sum_of)
done
if [ -n "${WORLDS:-}" ]; then [ $bad = 0 ] && echo "TRIAL 438 READING, WORLDS $WORLDS, PASSES" || echo "TRIAL 438 READING, WORLDS $WORLDS, FAILS"; exit 0; fi
echo "==== from here on the world 'lead', its pieces kept"
away "$O"; again_kept; r=$(again); echo "started again: ${r:20}"; cmp "$O/result.json" ../out/lead.json && cmp "$O/inner.json" ../out/inner_lead.json && echo "a second start gives the same result" || bad=1
back() { away "$O"; again_kept; away "$O"/{rule.txt,result.json,gates.json,inner.json,inner.txt}; }
echo "== the numbers counted again, by hand"
PYTHONPATH=$P $PY - "$O" <<'END' || bad=1
import json, sys, numpy as np, all371 as X
o = sys.argv[1]; d = json.load(open(f"{o}/result.json")); w = X.weights(X.COUNTS); main = d["main"].split("; ")[0]
get = {(s, m): np.stack([1 - np.load(f"{o}/{s}/parts/all_{m}_{r}_side.npy") for r in range(2)]) @ w for s in "ab" for m in ("T", "AE")}
got = d["T against AE"]["R2; " + d["main"]]
mid = np.mean([get[s, "T"][:, 0].mean() - get[s, "AE"][:, 0].mean() for s in "ab"])
r, draws = np.random.default_rng(7), []
for i in range(1, 1001):  # the copies drawn with other random numbers: the interval must agree nearly, the middle exactly
    c = {s: r.integers(0, 2, 2) for s in "ab"}; draws.append(np.mean([get[s, "T"][c[s], i].mean() - get[s, "AE"][c[s], i].mean() for s in "ab"]))
lo, hi = np.percentile(draws, [2.5, 97.5]); print("  by hand", round(mid, 5), round(lo, 4), round(hi, 4), "the job's", [round(x, 5) for x in got["pooled"]])
assert abs(mid - got["pooled"][0]) < 1e-12 and abs(lo - got["pooled"][1]) < .004 and abs(hi - got["pooled"][2]) < .004
plain = np.stack([1 - np.load(f"{o}/a/reads/T{i}_side.npy") for i in (42, 1)])[:, :, :253]; far = np.abs(plain - np.stack([1 - np.load(f"{o}/a/parts/all_T_{r}_side.npy") for r in range(2)])).max()
print("  the two readers of the plain measures differ by at most", far); assert far < 1e-9
END
echo "== the inner layer missing, or not readable: the answer stands"
stands() { local r; r=$(bash "$H/job_read438.sh" | tail -n 2 | cut -c21-420); echo "$1: $r"; [[ $r == *"$2"*"JOB DONE reading"* ]] || { echo "NOT AS IT SHOULD BE"; bad=1; }; want "ANSWER: LEAD CONFIRMED"; }
back; away "$O/INNER_AE_b_s42"; stands "one copy without it" "INNER READ"; inner "missing: AE, split b: 1 of 2 copies"
back; away "$O"/INNER_T_a_*; stands "none for T on a" "INNER READ"; inner "T, split a: 0 of 2 copies"
back; away "$O"/INNER_T_*; stands "none for T at all" "INNER LAYER NOT READ: no split has the inner layer"; [ ! -e "$O/inner.json" ] || bad=1
back; $PY -c "import sys, numpy as np; f = sys.argv[1]; x = np.load(f); x[:2] = x[1::-1].copy(); np.save(f, x)" "$O/inner/T_b_s1/ids.npy"; stands "other people" "INNER LAYER NOT READ: T, split b, seed 1: other people"
back; cp "$D/stage432/read432.py" ../read432.kept; echo "# changed" >> "$D/stage432/read432.py"; stands "a changed reading program" "is not the checked"; cp ../read432.kept "$D/stage432/read432.py"
echo "== the sign differs in one split (there T's and AE's pieces change places)"; back
for f in "$O"/b/parts/all_T_*; do g=${f/all_T_/all_AE_}; mv "$f" "$f.x"; mv "$g" "$f"; mv "$f.x" "$g"; done; r=$(again); echo "${r:20}"; head_of | tail -n 4
$PY - "$O/result.json" <<'END' || bad=1
import json, sys
d = json.load(open(sys.argv[1])); v = d["T against AE"]["R2; " + d["main"]]; print("  by split", v["split a"][0], v["split b"][0], d["word"]); assert v["split a"][0] > 0 > v["split b"][0] and d["word"] != "LEAD CONFIRMED"
END
echo "== T leaves no less bias (its bias pieces are AE's)"; back; for f in "$O"/[ab]/bias/T_*; do cp "${f/T_/AE_}" "$f"; done; r=$(again); echo "${r:20}"; want "ANSWER: NOT CONFIRMED"
echo "== less bias by the usual adjustment only"; back; $PY - "$O" <<'END'
import sys, numpy as np
from pathlib import Path
for f in Path(sys.argv[1]).glob("[ab]/bias/T_*.npz"):
    d, e = dict(np.load(f)), np.load(f.with_name(f.name.replace("T_", "AE_"))); d["bias"] = e["bias"]; np.savez(f, **d)
END
r=$(again); echo "${r:20}"; want "ANSWER: CONFIRMED IN PART"; want "the bias left by the gentler adjustment is not clearly less"
echo "== one copy missing: AE, seed 42, on b"; back; away "$O/join.json" "$O/DONE_AE_b_s42" "$O"/b/parts/all_AE_* ; away "$O"/b/bias/AE_*
r=$(again); echo "${r:20}"; want "MISSING COPIES: split b: AE has 1 of 2 copies"; none "not read"; want "ANSWER: LEAD CONFIRMED"
cp "$O/DONE_AE_b_s1" "$O/DONE_AE_b_s42"; r=$(again); echo "a copy that ends later: ${r:20}"; [[ $r == *"JOB FAILED"*"other copies"* ]] || bad=1
echo "== no T on b"; back; away "$O/join.json" "$O"/DONE_T_b_*; r=$(again); echo "${r:20}"; want "split b: T has 0 of 2 copies, so this split is not read"; want "ANSWER: CONFIRMED IN PART"; want "only one split was read"
echo "== refusals"
refused() { local r; r=$(again); echo "$1: ${r:20:330}"; [[ $r == *"JOB FAILED"*"$2"* ]] || { echo "NOT REFUSED AS IT SHOULD BE"; bad=1; }; [ ! -e "$O/rule.txt" ] || { echo "AN ANSWER WAS GIVEN"; bad=1; }; }
back; away "$O/join.json" "$O"/DONE_T_*; refused "no copy of T at all" "nothing is read"
cp "$A/stage418n2/result.json" ../saved_result.json
moved() { $PY - "$A/stage418n2/result.json" ../saved_result.json "$@" <<'END'
import json, sys
out, old, s, key, by = sys.argv[1:]; d = json.load(open(old)); d["sets"]["c"][s][key] += float(by); json.dump(d, open(out, "w"))
END
sums > /dev/null; }
back; moved b "whole, side" 0.0006; refused "G5, a saved reading moved by .0006" "G5 FAILS"; moved a "own, faint third, T1" 0.0006; refused "G5, a saved own part moved by .0006" "G5 FAILS"; moved b "bias, usual" -0.0006; refused "G5, a saved bias moved by .0006" "G5 FAILS"
moved a "whole, side" 0.0004; r=$(again); echo "a saved reading moved by .0004: ${r:20}"; [[ $r == *"JOB DONE"* ]] || bad=1
cp ../saved_result.json "$A/stage418n2/result.json"; back; refused "a saved file that is not the listed one" "is not the saved one"; sums > /dev/null
back; $PY - "$O/exports/T_a_s42.npz" <<'END'
import sys, numpy as np
d = dict(np.load(sys.argv[1])); d["ids_train"] = d["ids_train"].copy(); d["ids_test"] = d["ids_test"].copy(); d["ids_train"][0], d["ids_test"][0] = d["ids_test"][0], d["ids_train"][0]; np.savez(sys.argv[1], **d)
END
refused "a test person among a code's training people" "other people than the split"
back; echo "made_123_S_4567" > "$O/curves/note.json"; r=$(again); echo "an output that names a (made-up) person: ${r:20}"; [[ $r == *"JOB FAILED"*"subject ID"* ]] || bad=1
back; $PY -c "
import json, sys; f = sys.argv[1]; d = json.load(open(f)); d['curve'].pop(); json.dump(d, open(f, 'w'))" "$O/curves/AE_a_s1.json"; refused "a run without its last evaluation" "is not a whole run"
echo "==== the words, every branch"
PYTHONPATH=$P $PY - <<'END' || bad=1
import read438 as R
A = lambda r, g, u, e=(.05, .04), w=True: R.answer(r, {"gentler": g, "usual": u}, dict(zip("ab", e)), w)[0]
up, none, down, r = (.02, .01, .03), (.01, -.01, .03), (-.02, -.03, -.01), (.05, .02, .07)
assert A(r, up, up) == "LEAD CONFIRMED" and A((.03, .001, .05), up, up) == "LEAD CONFIRMED"
for got in (A((.05, -.001, .1), up, up), A((-.05, -.07, -.02), up, up), A((.05, 0, .1), up, up), A(r, none, none), A(r, down, none), A((.02, .01, .03), none, down)): assert got == "NOT CONFIRMED", got
for got in (A(r, up, none), A(r, down, up), A((.0299, .02, .04), up, up), A(r, up, up, (.11, -.01)), A(r, up, up, w=False)): assert got == "CONFIRMED IN PART", got
print("  words as the rules say; for example:", R.answer((.02, .01, .03), {"gentler": up, "usual": none}, {"a": .05, "b": -.01}, True)[1])
END
[ "$KEPT" = "$(sum_of)" ] && echo "the kept pieces are as they were" || { echo "A CASE CHANGED THE KEPT PIECES"; bad=1; }
[ $bad = 0 ] && echo "TRIAL 438 READING PASSES" || echo "TRIAL 438 READING FAILS"
