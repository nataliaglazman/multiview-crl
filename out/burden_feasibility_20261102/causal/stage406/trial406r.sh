#!/bin/bash
# Stage 406: the two CPU job scripts themselves, start to end, on made-up people, beside stage 400's made-up world (linked, not changed).   bash trial406r.sh WORK
# Changed on copies: 300 people of whom 80 are new (already so in that world), checksums of made-up files, number of processes, 20 studies a measure.
set -uo pipefail
cd "$(dirname "$0")" || exit 1
S=$PWD W=$1 OLD=/data/natalia/stage400_trial/read/checkout D=out/burden_feasibility_20261102 PY=/home/ng24/miniconda3/envs/monai_env/bin/python
[ ! -e "$W" ] || { echo "$W exists"; exit 1; }
mkdir -p "$W/bin"; cp -rs "$OLD" "$W/checkout" || exit 1
R=$W/checkout/$D; mkdir -p "$R/stage406"; cp "$S"/{read406.py,world406r.py,job_read406.sh,job_bias406.sh,rules_frozen.md} "$R/stage406/"
rm -f "$R"/stage400/read400.py; cp "$S/../stage400/read400.py" "$R/stage400/"
cp --remove-destination "$S"/../stage304/quick/*.py "$R/stage304/quick/"
cd "$W/checkout" || exit 1
export A=$D/adni H=$D/stage406 PYTHONDONTWRITEBYTECODE=1 PYTHONWARNINGS=ignore OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
P=$(eval "echo $(sed -n 's/^export PYTHONPATH=//p' "$D/stage406/job_read406.sh")")
PYTHONPATH=$P "$PY" "$D/stage406/world406r.py" make "$PWD" || exit 1
fix() { "$PY" - "$D" <<'END'
import hashlib, re, sys
from pathlib import Path
D = Path(sys.argv[1]); sha = lambda b: hashlib.sha256(b).hexdigest()[:12]
for job in (D / "stage406/job_read406.sh", D / "stage406/job_bias406.sh"):
    lines = job.read_text().splitlines()
    for i, x in enumerate(lines):
        if x.startswith("check $") or x.startswith("check eval"):
            _, path, old = x.split(); real = Path(path.replace("$A", str(D / "adni")).replace("$D", str(D)).replace("$H", str(D / "stage406")))
            if "/adni" in str(real) or real.name == "all371.py": lines[i] = f"check {path} {sha(real.read_bytes())}"
            else: assert sha(real.read_bytes()) == old, (path, "is not the cluster's")
        if x.startswith('for x in "R1 '):
            lines[i] = "for x in " + " ".join('"%s %s"' % (k, sha(b"".join((D / f"adni/stage371/parts/bias_{k}_side_{j}.npz").read_bytes() for j in range(18)))) for k in ("R1", "R1e", "P1e")) + "; do"
    job.write_text("\n".join(lines).replace("--jobs 14", "--jobs 6") + "\n")
END
}
fix || exit 1
printf '#!/bin/bash\ncase "$1" in */read406.py) exec %s %s/stage406/world406r.py driver "$@" ;; esac\nexec %s "$@"\n' "$PY" "$D" "$PY" > "$W/bin/python"; chmod +x "$W/bin/python"
export PATH=$W/bin:$PATH
O=$D/adni/stage406
again() { bash "$D/stage406/job_$1406.sh" 2>&1 | tail -n 1 | cut -c1-260; }  # kept pieces are used, so a second run is quick
echo "BIAS BEFORE THE READING: $(again bias)"
SECONDS=0; bash "$D/stage406/job_read406.sh" > "$W/read.log" 2>&1; echo "read: $SECONDS s: $(tail -n 1 "$W/read.log")"
"$PY" "$S/recount406.py" reading $O/draws.npz $O/result.json; echo "recount exit $?"
SECONDS=0; bash "$D/stage406/job_bias406.sh" > "$W/bias.log" 2>&1; echo "bias: $SECONDS s: $(tail -n 1 "$W/bias.log")"
"$PY" "$S/recount406.py" bias $O/bias_draws.npz $O/bias.json; echo "recount exit $?"
mkdir "$W/good"; cp $O/{result,bias,gate}.json $O/{rule,bias}.txt $O/{draws,bias_draws}.npz "$W/good/"
# --- spoilt inputs ---
"$PY" -c "
import json; d=json.load(open('$O/result.json')); d['questions'][\"partner's step\"]['question 1']['lead'][1]+=1e-6; json.dump(d,open('$W/bad.json','w'))"
"$PY" "$S/recount406.py" reading $O/draws.npz "$W/bad.json" | tail -n 1
X=$A/stage371/parts/bias_R1_side_3.npz; cp $X "$W/keep.npz"; "$PY" -c "
import numpy as np; d=dict(np.load('$X')); d['unread']=d['unread']+.0002; np.savez('$X',**d)"
echo "SPOILT stage 371's part, checksum: $(again read)"; fix; echo "SPOILT stage 371's reading by .0002: $(again read)"
cp "$W/keep.npz" $X; "$PY" -c "
import numpy as np; d=dict(np.load('$X')); d['bias']=d['bias']+.0006; np.savez('$X',**d)"; fix
cp "$W/good/result.json" $O/; echo "RESULT HOLDS" > $O/logs/result.log; echo "SPOILT stage 371's bias by .0006: $(again bias)"; cp "$W/keep.npz" $X; fix
cp $O/ids.npy "$W/ids.npy"; "$PY" -c "
import numpy as np; f='$O/ids.npy'; x=np.load(f); x[[0,1]]=x[[1,0]]; np.save(f,x)"
echo "SPOILT order of people: $(again read)"; cp "$W/ids.npy" $O/ids.npy
cp $O/a4.npz "$W/keep.npz"; "$PY" -c "
import numpy as np; d=dict(np.load('$O/a4.npz')); d['p8'][0,2,3]=np.nan; np.savez('$O/a4.npz',**d)"
rm $O/parts/p8_a4.npz; echo "SPOILT a number that is not finite: $(again read)"; cp "$W/keep.npz" $O/a4.npz
# the other answer: the autoencoder's 8 mm averages are those of another contrastive copy
mkdir "$W/p8"; mv $O/parts/p8_a*.npz "$W/p8/"
for s in "42 1" "1 2" "2 3" "3 4" "4 5" "5 42"; do set -- $s; mv $O/a$1.npz "$W/p8/run_a$1.npz"; "$PY" -c "
import numpy as np; d=dict(np.load('$W/p8/run_a$1.npz')); d['p8']=np.load('$O/c$2.npz')['p8']; np.savez('$O/a$1.npz',**d)"; done
echo "NO LEAD: $(again read)"; tail -n 1 $O/logs/result.log; echo "BIAS THEN: $(again bias)"
echo "x" >> "$D/stage406/rules_frozen.md"; echo "SPOILT rules: $(again read)"
