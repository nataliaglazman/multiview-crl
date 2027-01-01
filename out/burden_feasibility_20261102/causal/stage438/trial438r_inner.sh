#!/bin/bash
# Stage 438: the cases of trial438r.sh about the inner layer only, in the folder of an earlier trial whose world 'lead' is kept.   bash trial438r_inner.sh WORK
# Nothing is deleted: what a case must do without is moved to WORK/aside_inner.
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); W=$1; [[ $W == /data/natalia/stage438_trial/* ]] && [ -d "$W/kept" ] && [ ! -e "$W/aside_inner" ] || exit 1; mkdir "$W/aside_inner"; cd "$W/checkout" || exit 1
SRC=/data/natalia/stage384_trial/r1/checkout; D=out/burden_feasibility_20261102; PY=/home/ng24/miniconda3/envs/monai_env/bin/python J=${JOBS:-5}
export A=$D/adni H=$D/stage438 D PYTHONDONTWRITEBYTECODE=1 PYTHONWARNINGS=ignore OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
O=$A/stage438 count=0
away() { local x; count=$((count + 1)); mkdir -p "$W/aside_inner/$count"; for x in "$@"; do [ ! -e "$x" ] || mv "$x" "$W/aside_inner/$count/"; done; }
export PATH=$PWD/../bin:$PATH; bad=0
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
KEPT=$(sum_of); sums
echo "== the pod starts again before, and in the middle of, the inner layer: worked out again to the same numbers"
back() { away "$O"; again_kept; away "$O"/{rule.txt,result.json,gates.json,inner.json,inner.txt}; }
stands() { local r; r=$(bash "$H/job_read438.sh" | tail -n 2 | cut -c21-420); echo "$1: $r"; [[ $r == *"$2"*"JOB DONE reading"* ]] || { echo "NOT AS IT SHOULD BE"; bad=1; }; want "ANSWER: LEAD CONFIRMED"; }
same() { cmp "$O/inner.json" ../out/inner_lead.json && cmp "$O/result.json" ../out/lead.json && echo "the same numbers" || bad=1; }
back; stands "all pieces kept" "INNER READ"; same
back; away "$O/inner/read_b" "$O/inner/read_a/T1.npz"; stands "half of the pieces and links kept" "INNER READ"; same
echo "== the inner layer missing, or not readable: the answer stands"
back; away "$O/INNER_AE_b_s42"; stands "one copy without it" "INNER READ"; inner "missing: AE, split b: 1 of 2 copies"
back; away "$O"/INNER_T_a_*; stands "none for T on a" "INNER READ"; inner "T, split a: 0 of 2 copies"
back; away "$O"/INNER_T_*; stands "none for T at all" "INNER LAYER NOT READ: no split has the inner layer"; [ ! -e "$O/inner.json" ] || bad=1
back; $PY -c "import sys, numpy as np; f = sys.argv[1]; x = np.load(f); x[:2] = x[1::-1].copy(); np.save(f, x)" "$O/inner/T_b_s1/ids.npy"; stands "other people" "INNER LAYER NOT READ: T, split b, seed 1: other people"
back; cp "$D/stage432/read432.py" ../read432.kept; echo "# changed" >> "$D/stage432/read432.py"; stands "a changed reading program" "is not the checked"; cp ../read432.kept "$D/stage432/read432.py"
[ "$(sum_of)" = "$KEPT" ] && echo "the kept pieces are unchanged" || { echo "THE KEPT PIECES HAVE CHANGED"; bad=1; }
[ $bad = 0 ] && echo "TRIAL 438 INNER LAYER PASSES" || echo "TRIAL 438 INNER LAYER FAILS"
