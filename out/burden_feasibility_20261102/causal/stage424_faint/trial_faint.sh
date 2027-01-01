#!/bin/bash
# The add-on's job script itself, start to end, on made-up people, at low load.   bash trial_faint.sh WORK      (WORK: a new folder)
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); W=$1; [ ! -e "$W" ] || { echo "$W exists"; exit 1; }; mkdir -p "$W/bin" "$W/checkout"
SRC=/data/natalia/stage384_trial/r1/checkout; D=out/burden_feasibility_20261102; PY=/home/ng24/miniconda3/envs/monai_env/bin/python
(cd "$SRC" && tar cf - --exclude="$D/adni" .) | tar xf - -C "$W/checkout"; cd "$W/checkout" || exit 1
export A=$D/adni H=$D/stage424_faint D PYTHONDONTWRITEBYTECODE=1 PYTHONWARNINGS=ignore OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p "$A/stage384/local" "$A/stage212" "$H" "$D/stage418k"; cp "$SRC/$A/stage384/local/people.npz" "$A/stage384/local/"; cp "$SRC"/$A/stage212/*.npz "$A/stage212/"
cp "$HERE"/{RULES.md,faint424.py,groups419.json,saved418.json,job_faint424.sh,world_faint.py} "$H/"; cp "$HERE/../stage418/levels_real418.py" "$D/stage418k/"
printf '#!/bin/bash\ncase "$1 $2" in *"/faint424.py read") exec %s "$@" --new-people 80 ;; esac\nexec %s "$@"\n' "$PY" "$PY" > ../bin/python; chmod +x ../bin/python; export PATH=$PWD/../bin:$PATH
P=$(eval "echo $(sed -n 's/^export PYTHONPATH=//p' "$H/job_faint424.sh")")
bad=0
sums() { # the job with the checksums of the made-up files and fewer processes
    cp "$HERE/job_faint424.sh" "$H/"; $PY - "$D" <<'END'
import hashlib, re, sys
from pathlib import Path
D = Path(sys.argv[1]); job = D / "stage424_faint/job_faint424.sh"; other = []
def one(m):
    f = Path(m[1].replace("$A", str(D / "adni")).replace("$D", str(D)).replace("$H", str(D / "stage424_faint")))
    if not f.exists(): f.parent.mkdir(parents=True, exist_ok=True); f.write_text("made-up\n")
    now = hashlib.sha256(f.read_bytes()).hexdigest()[:12]
    if now != m[2]: other.append(f.name)
    return f"check {m[1]} {now}"
job.write_text(re.sub(r"^check (\S+) (\w+)$", one, job.read_text(), flags=re.M).replace("--jobs 14", "--jobs 2"))
print("made up or changed for this rehearsal:", other)
END
}
saved() { # stage 418's saved numbers, made up: S of this world by stage 418's function, run apart from the job; then moved by $2
    PYTHONPATH=$P $PY - "$A" "$H" "$1" "$2" <<'END'
import json, sys, numpy as np, all371 as X
A, H, source, by = sys.argv[1:]
faint = np.isin(X.NAMES, json.load(open(f"{H}/groups419.json"))["groups"]["faint"])
r = 1 - np.stack([np.load(f"{A}/stage424_faint/{source}/reads/S{i}_side.npy")[0, 253:506] for i in range(3)])
json.dump({"own, faintest third": float(r[:, faint].mean()) + float(by), "own, all 253": float((r @ X.weights(X.COUNTS)).mean())}, open(f"{H}/saved418.json", "w"))
END
}
job() { bash "$H/job_faint424.sh" "$1"; }
refused() { local r; r=$(job "$2"); echo "$1: $(tail -n 1 <<< "$r" | cut -c21-330)"; [[ $(tail -n 1 <<< "$r") == *"JOB FAILED"*"$3"* ]] && ! grep -q "T - S" <<< "$r" && [ ! -e "$A/stage424_faint/$2/result.txt" ] || { echo "NOT AS IT SHOULD BE"; bad=1; }; }
value() { grep "^$1:" "$A/stage424_faint/$2/result.txt"; }
for w in "stage424 differs" "stage404 same"; do
    set -- $w; echo "==== $1, world $2"; rm -rf "${A:?}/stage418d"; PYTHONPATH=$P $PY "$H/world_faint.py" "$A" $1 $2 || exit 1; cp "$HERE/saved418.json" "$H/"; sums
    refused "check 1 against the real saved numbers, which these made-up people cannot give" $1 "CHECK 1 FAILS"
    saved $1 .003; sums > /dev/null; refused "check 1, saved number moved by .003" $1 "CHECK 1 FAILS"
    saved $1 .001; sums > /dev/null; echo "saved number moved by .001: $(job $1 | tail -n 1 | cut -c21-)"; [ -s "$A/stage424_faint/$1/result.txt" ] || bad=1
    saved $1 0; sums > /dev/null; job $1 | sed 's/^20[0-9-]* [0-9:]* //' | grep -v "; T1\|; FLAIR"
    v=$(value "T - S; both scans; own, faintest third" $1); lo=$(grep -oE '\[[-+0-9.]+' <<< "$v" | tr -d '['); hi=$(grep -oE '[-+0-9.]+\]' <<< "$v" | tr -d ']')
    case $2 in differs) $PY -c "import sys; sys.exit(not $lo > 0)" ;; same) $PY -c "import sys; sys.exit(not $lo < 0 < $hi)" ;; esac && echo "as it should be ($2): $v" || { echo "NOT AS IT SHOULD BE: $v"; bad=1; }
    grep -qiE "\b(yes|edge|holds|wider|narrower|pass(es)?)\b" "$A/stage424_faint/$1/result.txt" && { echo "a verdict word"; bad=1; }
done
echo "==== refusals"
s=stage404; cp "$A/$s/result.json" ../kept.json
$PY -c "import json; d = json.load(open('../kept.json')); d['R2']['T; both scans'][0] += .0002; json.dump(d, open('$A/$s/result.json', 'w'))"; refused "check 2, a plain R2 moved by .0002" $s "CHECK 2 FAILS"; cp ../kept.json "$A/$s/result.json"
echo "made_123_S_4567" >> "$A/stage424_faint/$s/logs/note.log"; r=$(job $s | tail -n 1); echo "an output that names a (made-up) person: ${r:20}"; [[ $r == *"JOB FAILED"*"subject ID"* ]] || bad=1; rm "$A/stage424_faint/$s/logs/note.log" "$A/stage424_faint/$s"/result.*
echo "now JOB FAILED: made up" > "$A/logs/${s}_read.log"; refused "the reading job did not end well" $s "has not ended well"; echo "now JOB DONE" > "$A/logs/${s}_read.log"
echo "# x" >> "$H/faint424.py"; refused "a changed script" $s "is not the checked"; cp "$HERE/faint424.py" "$H/"
refused "another folder" stage999 "not a reading job's folder"
[ $bad = 0 ] && echo "TRIAL FAINT PASSES" || echo "TRIAL FAINT FAILS"
