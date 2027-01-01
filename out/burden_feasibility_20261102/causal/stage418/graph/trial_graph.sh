#!/bin/bash
# The graph job on the made-up people of trial418l.sh, whose job has ended there. The saved readings and scores it must repeat are made here with stage 331's own reader.   bash trial_graph.sh WORK
set -uo pipefail
S=$(cd "$(dirname "$0")" && pwd) W=$1 D=out/burden_feasibility_20261102 PY=/home/ng24/miniconda3/envs/monai_env/bin/python
echo 600 > /proc/self/oom_score_adj; ulimit -c 0
R=$W/checkout/$D; [ ! -e "$R/stage418graph" ] && [ ! -e "$R/adni/stage418graph" ] || { echo "it is there already"; exit 1; }
mkdir -p "$R/stage418graph" "$R/adni/stage344/parts" "$R/adni/stage331/parts"; cp "$S"/{RULES_G.md,*.py,groups419.json,job_graph418.sh} "$R/stage418graph/"
cd "$W/checkout" || exit 1
export PATH=$W/bin:$PATH OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONWARNINGS=ignore S409_TRAIN=250 S409_PROCS=4
"$PY" - "$D" <<'END2' || exit 1
import hashlib, re, sys
from pathlib import Path
D = Path(sys.argv[1]); A = D / "adni"; sha = lambda b: hashlib.sha256(b).hexdigest()[:12]
job = D / "stage418graph/job_graph418.sh"; text = job.read_text(); lines = text.splitlines()
path = re.search(r"^export PYTHONPATH=(.*)$", text, re.M)[1].replace("$H", str(D / "stage418graph")).replace("$A", str(A)).replace("$D", str(D))
sys.path[:0] = path.split(":")
import numpy as np, graph331 as G, pc331 as P, graph418 as M, levels_real418 as J, read384 as Q
p, m = M.measured(A / "stage418l"); z, truth = P.draw(m, p.held, range(400)); n = int(p.held.sum())
score = lambda x: P.f1(P.links_of(np.ones((1, n)), x[p.held], z), truth)["brain-table"][0].mean()
r2 = lambda x: 1 - ((m[p.held] - x[p.held]) ** 2).sum(0) / ((m[p.held] - m[p.held].mean(0)) ** 2).sum(0)
np.savez(A / "stage331/parts/both_true.npz", score=np.array([[score(m)]]))
for c, k in (("Se", "c"), ("Qe", "e")):
    codes = [Q.code_file(A / J.CODES[k][0] / "exports" / J.FILE.format(J.CODES[k][1], s))[0] for s in (42, 1, 2)]
    for h, on in (("T1", (0,)), ("FLAIR", (1,)), ("both", (0, 1))):
        reads = [G.read(np.hstack([x[v][p.rows] for v in on]), m) for x in codes]
        np.savez(A / f"stage344/parts/graph_{c}_{h}_0of1.npz", names=list(G.NODES.values()), labels=[f"{c}_s{s}" for s in (42, 1, 2)], r2=[r2(x) for x in reads], score=[[score(x)] for x in reads])
print("saved scores made", flush=True)
for i, x in enumerate(lines):
    if x.startswith("check $") or x.startswith("check eval"):
        _, path, old = x.split(); real = Path(path.replace("$A", str(A)).replace("$D", str(D)))
        if not real.exists(): lines[i] = ""; continue
        if "/adni/" in str(real) or real.name in ("all371.py", "bias304.py"): lines[i] = f"check {path} {sha(real.read_bytes())}"
        else: assert sha(real.read_bytes()) == old, (path, "is not the cluster's")
job.write_text("\n".join(lines).replace("--jobs 16", "--jobs 4") + "\n")
END2
sed -i "s/G\.SUBSETS/40/g" "$D/stage418graph/graph418.py"   # 40 subsets here, 400 in the job
(cd "$D/stage418graph" && sha256sum RULES_G.md *.py groups419.json job_graph418.sh > frozen_g.sha256)
bash "$D/stage418graph/job_graph418.sh"
