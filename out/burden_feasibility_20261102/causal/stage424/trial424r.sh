#!/bin/bash
# Stage 424: the reading job itself on made-up people, three worlds (world424r.py), its gate G5 against stage 404's own program, and its refusals.   bash trial424r.sh CHECKOUT
# CHECKOUT: a COPY of the checkout of stage 384's rehearsal. The training and choosing jobs are rehearsed by mock424.sh, on made-up scans.
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); cd "$1" || exit 1
[[ $PWD == */stage424_trial/* ]] || { echo "not a copy of this stage's own"; exit 1; }
D=out/burden_feasibility_20261102; export A=$D/adni H=$D/stage424 PY=/home/ng24/miniconda3/envs/monai_env/bin/python J=${JOBS:-6}
export PYTHONDONTWRITEBYTECODE=1 PYTHONWARNINGS=ignore OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
rm -rf "${H:?}" "${A:?}/stage404" "$D/stage404" "${A:?}"/stage424*; mkdir -p "$H" "$D/stage404" ../bin424; cp "$HERE"/{read424.py,world424r.py,saved424.txt,RULES.md} "$H/"; cp "$HERE/../stage404/read404.py" "$D/stage404/"
P=$(eval "echo $(sed -n 's/^export PYTHONPATH=//p' "$HERE/job_read424.sh")")
printf '#!/bin/bash\ncase "$1" in */read424.py | */read404.py) exec %s %s/world424r.py driver "$@" ;; esac\nexec %s "$@"\n' "$PY" "$H" "$PY" > ../bin424/python; chmod +x ../bin424/python
export PATH=$PWD/../bin424:$PATH
sums() { # the job script with the checksums of the made-up files
    cp "$HERE/job_read424.sh" "$H/"
    $PY - "$D" "$J" "$HERE" <<'END'
import hashlib, re, sys
from pathlib import Path
D, J, HERE = sys.argv[1:]; D = Path(D); sha = lambda f: hashlib.sha256(Path(f).read_bytes()).hexdigest()[:12]
lines = []
for l in (Path(HERE) / "saved424.txt").read_text().splitlines():
    f = D / "adni" / l.split()[0]
    if not f.exists(): f.parent.mkdir(parents=True, exist_ok=True); f.write_text("made-up\n")
    lines.append(f"{l.split()[0]} {sha(f)}\n")
(D / "stage424/saved424.txt").write_text("".join(lines))
job, code = D / "stage424/job_read424.sh", []
def one(m):
    f = Path(m[1].replace("$A", str(D / "adni")).replace("$D", str(D)).replace("$H", str(D / "stage424"))); now = sha(f) if f.exists() else "missing"
    if now != m[2] and "/adni/" not in str(f): code.append(f.name)
    return f"check {m[1]} {now}"
job.write_text(re.sub(r"^check (\S+) (\w+)$", one, job.read_text(), flags=re.M).replace("--jobs 14", f"--jobs {J}"))
print("code or lists that differ from the cluster's in this rehearsal:", code)
END
}
read_it() { SECONDS=0; bash "$H/job_read424.sh" | cut -c1-420; echo "$SECONDS s"; }
bad=0; want() { grep -qF "$1" "$A/stage424/rule.txt" 2> /dev/null && echo "as it should be: $1" || { echo "NOT FOUND: $1"; bad=1; }; }
for world in wider noedge nothing; do
    echo "==== world $world"
    [ -d "$A/stage424" ] && mv "$A/stage424" "$A/stage424_before"
    PYTHONPATH=$P $PY "$H/world424r.py" make "$A" $world || exit 1
    if [ $world = wider ]; then # the saved numbers: stage 404's program on the same codes
        for step in "join O A" "prepare O A" "arms O --jobs $J" "bias O --jobs $J" "result O A"; do
            step=${step/ O/ $A/stage404}; PYTHONPATH=$D/stage404:$P python "$D/stage404/read404.py" ${step/% A/ $A} > ../s404.log 2>&1 || { tail -n 3 ../s404.log; exit 1; }
        done; echo "saved numbers made by stage 404's program: $(tail -n 1 ../s404.log | cut -c1-200)"
    else # T, S and AE are the same codes in every world: their pieces are kept, as in a pod that starts again
        for d in parts bias; do mkdir -p "$A/stage424/$d"; cp "$A/stage424_before/$d"/*{T,S,AE}_[012]_* "$A/stage424/$d/"; done
    fi
    sums; read_it; grep -v "^  " "$A/stage424/rule.txt"
    case $world in
        wider) want "]: YES"; want "EDGE HOLDS"; want ": WIDER"; grep -E "^2\..*: YES$" "$A/stage424/rule.txt" && bad=1 ;;
        noedge) grep -E "^1\..*: YES$" "$A/stage424/rule.txt" && bad=1; grep -qE "^2\..*: YES$" "$A/stage424/rule.txt" && echo "as it should be: 2 YES" || bad=1; want "]: no edge"; want ": narrower" ;;
        nothing) want "1. Does a bigger batch help contrastive further? T2 - T: no: not chosen in the tuning"; want "2. Does a bigger batch help the autoencoder? AE2 - AE: no: not chosen in the tuning"
            want "NO NEW SET-UP WAS CHOSEN: this repeats a comparison that was already seen in stage 404. The autoencoder's bigger batch was tried and lost in the tuning."; want "W +0.0000 [+0.0000, +0.0000]: the same" ;;
    esac
    mkdir -p ../out424; cp "$A/stage424/rule.txt" ../out424/$world.txt; rm -rf "$A/stage424_before"
done
echo "==== refusals"
refused() { local r; r=$(bash "$H/job_read424.sh" | tail -n 1 | cut -c21-330); echo "$1: $r"; [[ $r == *"JOB FAILED"*"$2"* ]] || { echo "NOT REFUSED AS IT SHOULD BE"; bad=1; }; }
cp "$A/stage404/result.json" ../saved_result.json
moved() { $PY - "$A/stage404/result.json" ../saved_result.json "$@" <<'END'
import json, sys
out, old, part, key, by = sys.argv[1:]; d = json.load(open(old)); k = next(k for k in d[part] if k.startswith(key)); d[part][k][0] += float(by); json.dump(d, open(out, "w"))
END
sums > /dev/null; }
moved R2 "AE; both" 0.0002; rm "$A/stage424/rule.txt"; refused "G5, a saved reading moved by .0002" "G5 FAILS"; [ -e "$A/stage424/rule.txt" ] && bad=1
moved bias "T; both scans; usual" 0.0006; refused "G5, a saved bias moved by .0006" "G5 FAILS"
moved R2 "AE; both" 0.00005; r=$(bash "$H/job_read424.sh" | tail -n 1); echo "a saved reading moved by .00005: ${r:20}"; [[ $r == *"JOB DONE"* ]] || bad=1
cp ../saved_result.json "$A/stage404/result.json"; refused "a saved file that is not the listed one" "is not the saved one"; sums > /dev/null
echo E > "$A/stage424/CHOICE_contrastive"; refused "E chosen, its final runs not done" "is not done"
for s in 42 1 2; do touch "$A/stage424/DONE_final_E_s$s"; echo x > "$A/stage424/DONE_final_E_s$s"; done; refused "a choice file that is not choice.json's" "choice"
echo D > "$A/stage424/CHOICE_contrastive"; echo "made_123_S_4567" >> "$A/stage424/curves/final_E_s42.json"; refused "an output that names a (made-up) person" "subject ID"; rm "$A/stage424/curves/final_E_s42.json"
echo "==== the words, every branch"
PYTHONPATH=$P $PY - <<'END' || bad=1
import read424 as R
H, E, W = R.helps, R.edge, R.wider
both = lambda a, b: {"gentler": a, "usual": b}
up, none, down = (.02, .01, .03), (.01, -.01, .03), (-.02, -.03, -.01)
assert [H(v) for v in ((.012, .001, .02), (.010, .0001, .02), (.009, .001, .02), (.012, -.001, .02), (.004, -.002, .0099), (-.02, -.03, -.01), (.004, .001, .0099))] == ["YES", "YES", "can't tell", "can't tell", "no gain worth having", "no gain worth having", "no gain worth having"]
assert E((.05, .02, .07), both(up, up)) == ("EDGE HOLDS", "") and E((.03, .01, .05), both(up, up))[0] == "EDGE HOLDS"
for r, l, w in (((.05, -.001, .1), (up, up), "no edge"), ((-.05, -.07, -.02), (up, up), "no edge"), ((.05, .02, .07), (none, none), "no edge"), ((.05, .02, .07), (down, none), "no edge"),
                ((.05, .02, .07), (up, none), "edge in part"), ((.05, .02, .07), (none, up), "edge in part"), ((.029, .02, .04), (up, up), "edge in part"), ((.05, .02, .07), (up, down), "edge in part")):
    assert E(r, both(*l))[0] == w, (r, l, E(r, both(*l)))
print("  in part, for example:", E((.05, .02, .07), both(up, none))[1], "|", E((.029, .02, .04), both(up, up))[1])
assert [W(v) for v in ((.01, .001, .02), (.02, -.001, .04), (.009, .001, .02), (-.01, -.02, -.001), (-.009, -.02, -.001), (-.02, -.05, .01), (0, 0, 0))] == ["WIDER", "the same", "the same", "narrower", "the same", "the same", "the same"]
print("  words as the rules say")
END
[ $bad = 0 ] && echo "TRIAL 424 READING PASSES" || echo "TRIAL 424 READING FAILS"
