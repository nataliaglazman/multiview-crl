#!/bin/bash
# The job script itself, start to end, on made-up people.   bash trial447.sh WORK      (WORK: a new folder)
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); C=$HERE/..; W=$1; [ ! -e "$W" ] || { echo "$W exists"; exit 1; }; mkdir -p "$W/bin" "$W/checkout"
SRC=/data/natalia/stage384_trial/r1/checkout; D=out/burden_feasibility_20261102; PY=/home/ng24/miniconda3/envs/monai_env/bin/python
(cd "$SRC" && tar cf - --exclude="$D/adni" .) | tar xf - -C "$W/checkout"; cd "$W/checkout" || exit 1
A=$D/adni H=$D/stage447; export D PYTHONDONTWRITEBYTECODE=1 PYTHONWARNINGS=ignore OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 JOBS=6
mkdir -p "$A/stage384/local" "$A/stage212"; cp "$SRC/$A/stage384/local/people.npz" "$A/stage384/local/"; cp "$SRC/$A/stage384/ids.npy" "$A/stage384/"; cp "$SRC"/$A/stage212/*.npz "$A/stage212/"
for s in 384 406 400 415 420 409b 355 345 343 340 410 371 375 376 344 339; do mkdir -p $D/stage$s; cp -Ln "$C/stage$s"/*.py "$C/stage$s"/*.json "$D/stage$s/" 2> /dev/null; done
mkdir -p $D/stage418u $D/stage418own; cp "$C"/stage418/*.py "$C"/stage418/groups419.json $D/stage418u/; [ -e $D/stage409b/layers409.py ] || cp "$C"/stage409/layers409.py $D/stage409b/
ln -s "$PY" ../bin/python; export PATH=$PWD/../bin:$PATH
P=$(D=$D A=$A H=$H; eval "echo $(sed -n 's/^export PYTHONPATH=//p' "$HERE/job447.sh")")
bad=0
fresh() { mkdir -p $H; cp "$HERE"/{NOTES.md,own447.py,job447.sh,known447.json,world447.py} $H/; cp "$C/stage418/own/own418.py" $D/stage418own/; }
sums() { # checksums of this world into the job's copy
    (cd $D/stage418u && sha256sum -- *.py > frozen_u.sha256)
    $PY - <<'END'
import hashlib, os, re
from pathlib import Path
D = Path(os.environ["D"]); job = D / "stage447/job447.sh"; other = []
def one(m):
    f = Path(m[1].replace("$A", str(D / "adni")).replace("$D", str(D)))
    now = hashlib.sha256(f.read_bytes()).hexdigest()[:12]
    if now != m[2]: other.append(f.name)
    return f"check {m[1]} {now}"
job.write_text(re.sub(r"^check (\S+) (\w+)$", one, job.read_text(), flags=re.M)); print("other files than the real ones:", other)
END
    freeze; }
freeze() { (cd $H && sha256sum NOTES.md own447.py known447.json job447.sh > frozen.sha256); }
job() { bash $H/job447.sh "$1"; }
refused() { # WHAT now|late TEXT
    local r; r=$(job "$2"); echo "$1: $(tail -n 1 <<< "$r" | cut -c21-330)"
    [[ $(tail -n 1 <<< "$r") == *"JOB FAILED"*"$3"* ]] && ! grep -rqs "LEADS\|ABOUT THE SAME\|CAN'T TELL" <(echo "$r") $A/stage447/$2/*.txt $A/stage447/$2/logs/check.log && [ ! -e $A/stage447/$2/result.txt ] || { echo "NOT AS IT SHOULD BE"; bad=1; }; }
want() { grep -q "$1" $A/stage447/$2/result.txt && echo "as made: $1" || { echo "NOT AS MADE: $1"; bad=1; }; }
for w in same leads; do
    echo "==== world $w"; rm -rf $A/stage447 $A/made $A/stage418five; fresh; PYTHONPATH=$P $PY $H/world447.py $w || exit 1; sums
    for x in now late; do t0=$SECONDS; job $x | cut -c1-420; echo "$x: $((SECONDS - t0)) s"
        $PY "$HERE/recount447.py" $A/stage447/$x/draws.npz $A/stage447/$x/result.json || bad=1; done
    if [ $w = leads ]; then for k in "RULE 1.*faintest 64: LEADS" "RULE 2.*faintest 64: LEADS" "RULE 3.*contrastive network; faintest 64: YES"; do want "$k" now; done; want "RULE 4.*faintest 64: LEADS" late
    else for k in "RULE 1.*faintest 64: \(ABOUT\|CAN'T\)" "RULE 3.*the autoencoder; faintest 64: YES"; do want "$k" now; done; want "RULE 4.*faintest 64: \(ABOUT\|CAN'T\)" late; fi
done
cat $A/stage447/now/result.txt | cut -c1-260 | head -40
echo "==== spoiled"
again() { rm -rf $A/stage447; }
spoil() { $PY - "$@" <<'END'
import json, sys
f, *way, by = sys.argv[1:]; d = json.load(open(f)); x = d
for k in way[:-1]: x = x[int(k) if isinstance(x, list) else k]
k = int(way[-1]) if isinstance(x, list) else way[-1]; x[k] += float(by); json.dump(d, open(f, "w"))
END
}
cp $H/known447.json ../known.json; back() { cp ../known.json $H/known447.json; freeze; }
again; spoil $H/known447.json plain b T1 2 .0006; freeze; refused "one network's plain R2 .0006 away" now "known numbers do not come back"; back
again; spoil $H/known447.json own t side faint -.0006; freeze; refused "an own part .0006 away" now "known numbers do not come back"; back
again; spoil $A/stage427/result.json arms b_FLAIR copies 1 .001; refused "stage 427's plain R2 .001 away" late "known numbers do not come back"
again; mv $A/stage427/result.json ../r.json; refused "stage 427 not read yet" late "no readings yet"; mv ../r.json $A/stage427/result.json
again; f=$A/stage418five/reads/c1_side.npy; cp $f ../c1.npy; $PY -c "import numpy as np; x = np.load('$f'); x[3, 253:506] += .001; np.save('$f', x)"; refused "a saved row moved" now "does not come back"; cp ../c1.npy $f
again; f=$(ls $A/stage420/exports/*own256share*s1_*.npz); cp $f ../b1.npz; echo x >> $f; refused "a changed code" now "another file for b1"; cp ../b1.npz $f
again; f=$(ls $A/stage427/exports/*s2_*.npz); cp $f ../z2.npz; $PY -c "
import numpy as np
d = dict(np.load('$f')); d['ids_test'] = d['ids_test'][::-1]; np.savez('$f', **d)"; refused "people in another order" late "other people"; cp ../z2.npz $f
again; $PY -c "
import json, numpy as np
d = dict(np.load('$f')); d['meta'] = json.dumps({'run': 'x', 'step': 20000}); np.savez('$f', **d)"; refused "another network's file" late "not the expected network"; cp ../z2.npz $f
again; echo "# x" >> $H/own447.py; refused "a changed program" now "a frozen file changed"
[ $bad = 0 ] && echo "TRIAL 447 PASSES" || echo "TRIAL 447 FAILS"
