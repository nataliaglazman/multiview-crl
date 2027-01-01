#!/bin/bash
# The job script itself on made-up people, in stage 371's rehearsal folder (WORLD/checkout, 300 people with 253 measures, 24-unit codes).   bash trial.sh WORLD WORK
# Changed by sed on copies: sizes, checksums, and the table (world371.py's). Stage 313's saved parts are made by score313.py's own read command. Then each check must be able to fail.
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); C=$(cd "$HERE/../../.." && pwd); D=out/burden_feasibility_20261102 PY=/home/ng24/miniconda3/envs/monai_env/bin/python W=$2
[ ! -e "$W" ] || { echo "$W exists"; exit 1; }
mkdir -p "$W"; cp -r "$1/checkout" "$W/checkout"; cd "$W/checkout" || exit 1
A=$D/adni; export PYTHONDONTWRITEBYTECODE=1 PYTHONWARNINGS=ignore OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
mkdir -p $D/stage313/score $D/stage371/averaged "$A/stage313/score/parts"
cp "$C"/stage313/score/*.py $D/stage313/score/
for s in 311 309 291 290 287 281 260 251 222 187 208 90; do mkdir -p $D/stage$s; cp -n "$C/stage$s"/*.py "$C/stage$s"/*.json $D/stage$s/ 2> /dev/null; done
cp "$HERE"/{averaged371.py,parcel_rows.py,job_averaged.sh} $D/stage371/averaged/
sed -i 's/^UNITS, PEOPLE, TABLE = .*/UNITS, PEOPLE, TABLE = 24, (250, 180), (300, 80, 253)/' $D/stage371/averaged/averaged371.py
sed -i 's/^PEOPLE = (1121, 431)/PEOPLE = (250, 180)/' $D/stage313/score/score313.py
export PYTHONPATH=$D/stage313/score:$D/stage311:$D/stage309:$D/stage304/quick:$D/stage291:$D/stage287:$D/stage281:$D/stage260:$D/stage251:$D/stage187:$D/stage208:$D/stage90:$D:out/regional_pilot_20261028/shim:.
cat > $D/stage371/averaged/fake313.py <<'END'
import re, sys
import both304 as B, score313 as S, world371
B.table = world371.table
E = "out/burden_feasibility_20261102/adni/stage290/exports/adni_n4_192_codebatch_predict0_c512_20k_j3_{}5_scanonly_s{}_step{}.npz"
S.paths = lambda _: {"R1": {s: (E.format("aeenc", s, k), None) for s, k in ((42, "16k"), (1, "10k"), (2, "12k"))}, "P1t": {s: (f"{'out/burden_feasibility_20261102/adni'}/{f}", None) for s, f in zip((42, 1, 2), P)}}
sys.path.append("out/burden_feasibility_20261102/stage371")
import ast
t = open("out/burden_feasibility_20261102/stage371/all371.py").read()
import all371
P = [f for f, _ in all371.FILES["P1e"]]
for k, h in (("R1", "average"), ("R1", "both"), ("P1t", "both")):
    sys.argv = ["score313.py", "read", f"out/burden_feasibility_20261102/adni/stage313/score/parts/read_{k}_{h}.npz", "--kind", k, "--how", h, "--adni", "out/burden_feasibility_20261102/adni"]
    S.main()
END
X=$D/stage371:$D/stage344:$D/stage339:$D/stage328:$D/stage331:$D/stage323:$D/stage318:$D/stage305
PYTHONPATH=$PYTHONPATH:$X "$PY" $D/stage371/averaged/fake313.py || exit 1
"$PY" - <<'END'
import hashlib
from pathlib import Path
D = Path("out/burden_feasibility_20261102"); j = D / "stage371/averaged/job_averaged.sh"; L = j.read_text().splitlines()
real = lambda p: Path(p.replace("$A", str(D / "adni")).replace("$H", str(D / "stage371/averaged")).replace("$D", str(D)))
for i, x in enumerate(L):
    if x.startswith("check $"):
        _, p, h = x.split(); f = real(p)
        if not f.exists(): assert p.startswith("$A/"), f; f.parent.mkdir(parents=True, exist_ok=True); f.write_text("made-up\n")
        got = hashlib.sha256(f.read_bytes()).hexdigest()[:12]
        if got != h:
            if p.startswith("$D/") and f.name != "score313.py": print("DIFFERS FROM THE CLUSTER:", p)
            L[i] = f"check {p} {got}"
j.write_text("\n".join(L) + "\n")
END
mkdir -p "$W/bin"
cat > "$W/bin/python" <<END
#!/bin/bash
case "\$1" in *averaged371.py) PYTHONPATH=\$PYTHONPATH:$X exec $PY $D/stage371/world371.py driver "\$@" ;; esac
exec $PY "\$@"
END
chmod +x "$W/bin/python"; export PATH=$W/bin:$PATH; unset PYTHONPATH
J=$D/stage371/averaged/job_averaged.sh O=$A/stage371avg
time bash $J > "$W/job.log" 2>&1; cat "$W/job.log"; tail -n 1 "$W/job.log" | grep -q 'AVERAGED DONE$' || exit 1
cp -r $O "$W/first"
bash $J | tail -n 1 | grep -q 'AVERAGED DONE$' && cmp $O/rows_averaged.txt "$W/first/rows_averaged.txt" || exit 1
for f in read_R1_average read_F16_both; do  # a changed number in either must stop the job before the averaged code is read
    "$PY" - "$O/$f.npz" <<'END' || exit 1
import sys, numpy as np
d = dict(np.load(sys.argv[1])); d["r2"][1, 7] += 1e-4; np.savez(sys.argv[1], **d)
END
    rm "$O/read_F16_average.npz"
    bash $J | tee "$W/fail_$f.log" | tail -n 1 | grep 'AVERAGED FAILED: a check fails' && [ ! -e "$O/read_F16_average.npz" ] || exit 1
    grep FAILS "$W/fail_$f.log"; cp "$W/first/"*.npz "$O/"
done
"$PY" - "$O" "$A" <<'END' || exit 1
# the averaged code made again by hand: each unit standardized on the training people, then the mean of the two scans; read by a plain call
import sys, numpy as np
O, A = sys.argv[1:]
d = np.load(f"{A}/stage330/joined/F16_s1.npz"); print("a made-up F16 file holds", d.files[:8])
r = np.load(O + "/read_F16_average.npz"); b = np.load(O + "/read_F16_both.npz")
print("made-up means, averaged", r["r2"].mean(1).round(4), "side by side", b["r2"].mean(1).round(4)); assert np.abs(r["r2"] - b["r2"]).max() > 1e-3
END
echo "TRIAL DONE"
