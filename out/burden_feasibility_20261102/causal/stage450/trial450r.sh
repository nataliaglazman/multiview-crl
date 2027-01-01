#!/bin/bash
# Stage 450: the reading job itself on made-up people, in a copy of stage 384's rehearsal folder.   bash trial450r.sh WORK WORLD...
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); C=$HERE/..; W=$1; shift; mkdir -p "$W"
SRC=/data/natalia/stage384_trial/r1/checkout; D=out/burden_feasibility_20261102; PY=/home/ng24/miniconda3/envs/monai_env/bin/python; bad=0
export D PYTHONDONTWRITEBYTECODE=1 PYTHONWARNINGS=ignore OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
for world in "$@"; do
    echo "==== world $world"; M=$W/$world/checkout; [ ! -e "$M" ] || { echo "$M exists"; exit 1; }; mkdir -p "$M" "$W/$world/bin"
    (cd "$SRC" && tar cf - --exclude="$D/adni/stage330/exports" --exclude="$D/adni/stage37[0-9]/parts" --exclude="$D/adni/stage384/layers" --exclude="$D/adni/stage384/features_*" --exclude="$D/adni/stage384/local/gram_*" --exclude="$D/adni/stage384/parts" --exclude="$D/adni/stage384/bias" .) | tar xf - -C "$M"
    cd "$M" || exit 1; export A=$D/adni H=$D/stage450
    for f in stage440/mem440.py stage222/memorisation.py stage222/seed_stability.py stage420/read420.py stage415/read415.py stage406/read406.py stage400/read400.py stage424_faint/faint424.py stage424_faint/groups419.json; do mkdir -p "$D/$(dirname $f)"; cp "$C/$f" "$D/$f"; done
    mkdir -p "$D/stage418k" "$H"; cp "$C/stage418/levels_real418.py" "$D/stage418k/"; cp "$HERE"/{RULES.md,known450.json,saved450.txt,read450.py,world450.py,world450r.py,job_read450.sh} "$H/"
    P=$(eval "echo $(sed -n 's/^export PYTHONPATH=//p' "$H/job_read450.sh")")
    PYTHONPATH=$P $PY "$H/world450r.py" "$A" $world || exit 1
    printf '#!/bin/bash\ncase "$1" in */read450.py) exec %s %s "$@" ;; esac\nexec %s "$@"\n' "$PY" "$H/world450.py" "$PY" > ../bin/python; chmod +x ../bin/python
    sums() { # the job with the checksums of the made-up files and fewer processes
        cp "$HERE/job_read450.sh" "$H/"; $PY - "$D" <<'END'
import hashlib, re, sys
from pathlib import Path
D = Path(sys.argv[1]); job = D / "stage450/job_read450.sh"; made = []
sha = lambda f: hashlib.sha256(f.read_bytes()).hexdigest()[:12]
def one(m):
    f = Path(m[1].replace("$A", str(D / "adni")).replace("$D", str(D)).replace("$H", str(D / "stage450")))
    if not f.exists(): f.parent.mkdir(parents=True, exist_ok=True); f.write_text("made-up\n")
    if sha(f) != m[2]: made.append(f.name)
    return f"check {m[1]} {sha(f)}"
s = D / "stage450/saved450.txt"; lines = []
for l in s.read_text().splitlines():
    f = D / "adni" / l.split()[0]
    if not f.exists(): f.parent.mkdir(parents=True, exist_ok=True); f.write_text("made-up\n")
    lines.append(f"{l.split()[0]} {sha(f)}\n")
s.write_text("".join(lines))
job.write_text(re.sub(r"^check (\S+) (\w+)$", one, job.read_text(), flags=re.M).replace("--jobs 14", "--jobs 6"))
print("made up or changed for this rehearsal:", made)
END
    }
    job() { PATH=$M/../bin:$PATH bash "$H/job_read450.sh"; }
    sums; SECONDS=0; job > ../job.log; cut -c21-420 ../job.log; echo "$SECONDS s"
    tail -n 1 ../job.log | grep -q "G5 FAILS" && [ ! -e "$A/stage450/rule.txt" ] && echo "as it should be: with the real saved numbers no answer is given" || { echo NOT AS IT SHOULD BE; bad=1; }
    PYTHONPATH=$P $PY - "$A/stage450" "$H/known450.json" <<'END'
import json, sys, numpy as np, fair344, read384 as Q, read450 as R, all371 as X, faint424
from pathlib import Path
o = Path(sys.argv[1]); w = next(iter(Q.groups().values())); L = lambda k: float(fair344.drawn(Q.reading(o, k, Q.BOTH) @ w)[0])
faint = np.isin(X.NAMES, json.loads((Path(faint424.__file__).parent / "groups419.json").read_text())["groups"]["faint"])
json.dump({"T - S": L("T") - L("S"), "T - AE": L("T") - L("AE"), "drops of T": json.load(open(o / "memorise.json"))["T"]["own-part drop"], "T, faintest third": float(np.median([(1 - np.load(o / f"reads/T{i}_side.npy")[0, 253:506])[faint].mean() for i in range(3)]))}, open(sys.argv[2], "w"))
END
    sums > /dev/null; job | tail -n 1 | cut -c21-; head -n 8 "$A/stage450/rule.txt"
    grep -aE "^  (agreement|changed scans: curve; read|bias|memorising)" "$A/stage450/rule.txt" | cut -c1-200
    r=$A/stage450/rule.txt; has() { grep -q "$1" "$r" || { echo "MISSING: $1"; bad=1; }; }
    case $world in
        helps) has "THE HEAD HELPS"; has "NO SIGN OF MORE STYLE"; has "LESS$"; has "WORTH A CONFIRMATION" ;;
        style) has "THE HEAD HELPS"; has "STYLE CREEPS IN"; has "NOT USED AS OUR CODE" ;;
        same) grep -q "THE HEAD HELPS" "$r" && bad=1; has "NOT CLEARLY LESS"; has "NO SIGN OF MORE STYLE"; has "NOTHING CHANGES" ;;
    esac
    echo "x 123_S_4567" >> "$A/stage450/join.json.txt"; mv "$A/stage450/join.json.txt" "$A/stage450/note.json"; job | tail -n 1 | cut -c21-; mv "$A/stage450/note.json" ../
    mv "$A/stage450/DONE_H_s1" ../; job | tail -n 1 | cut -c21-; mv ../DONE_H_s1 "$A/stage450/"
done
[ $bad = 0 ] && echo "TRIAL 450 READING PASSES" || echo "TRIAL 450 READING FAILS"
