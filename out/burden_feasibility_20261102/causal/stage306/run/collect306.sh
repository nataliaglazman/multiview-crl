#!/bin/bash
# Stage 306, from the Mac, once burden-s306-c64 is DONE: copies the five runs, their logs and ten code files from the cluster to the PC, then the codes and training
# reports to the Mac (checksums compared at each hop), and scores both sets: c64_end (step 60,000) and c64_20000 (the kept copy). Deletes nothing.
set -euo pipefail
cd /private/tmp/claude-502/s/794991359170/scratchpad/work/rules/wide/s306/run; mkdir -p codes
ssh -o BatchMode=yes -o ConnectTimeout=20 mark-pc 'bash -s' <<'PC'
set -euo pipefail
cd /home/ng24/projects/multiview-crl/out/burden_feasibility_20261102; R=/nfs/home/nglazman/crl-2/multiview-crl/out/burden_feasibility_20261102; S=causal/stage306
ssh -o BatchMode=yes aicheadnode "test -e $R/stage306/DONE_c64" || { echo "the job is not DONE"; exit 1; }
mkdir -p $S/bundles $S/logs
P=ssl_ae_recon_restail_t104_causal_nofield_fixedpos_c64_60k_a100_s
for s in 76 77 78 79 80; do [ -e runs/$P$s ] || rsync -a aicheadnode:$R/runs/$P$s runs/; rsync -a aicheadnode:$R/logs/$P$s.log logs/; done
rsync -a aicheadnode:$R/stage306/bundles/ $S/bundles/; rsync -a aicheadnode:$R/stage306/logs/ $S/logs/
list="stage306/bundles/*.npz runs/$P*/model.pt runs/$P*/report.json runs/$P*/step_20000/*"
ssh -o BatchMode=yes aicheadnode "cd $R && sha256sum $list" | sed "s,stage306/bundles,$S/bundles," | sha256sum -c --quiet && echo "PC: $(ls $S/bundles/*.npz | wc -l) code files and 5 runs, all checksums right"
for s in 76 77 78 79 80; do cp runs/$P$s/report.json $S/bundles/report_end_s$s.json; cp runs/$P$s/step_20000/report.json $S/bundles/report_20000_s$s.json; done
PC
rsync -a mark-pc:/home/ng24/projects/multiview-crl/out/burden_feasibility_20261102/causal/stage306/bundles/ codes/
python3 - <<'PY'
import json
from pathlib import Path
H = Path(".").resolve(); d = json.loads((H / "sets.json").read_text())
for at, note in (("end", "60,000 steps"), ("20000", "the copy kept at step 20,000")):
    c = [H / f"codes/c64_{at}_s{s}.npz" for s in range(76, 81)]; r = [H / f"codes/report_{at}_s{s}.json" for s in range(76, 81)]; assert all(f.exists() for f in c + r)
    steps = {json.loads(f.read_text())["history"][-1]["step"] for f in r}; assert steps == {60000 if at == "end" else 20000}, steps
    d[f"c64_{at}"] = {"units": 64, "note": note, "codes": list(map(str, c)), "reports": list(map(str, r))}
(H / "sets.json").write_text(json.dumps(d, indent=1)); print("sets ready:", [k for k in d if k.startswith("c64")])
PY
export VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python3 score306.py measure 9 c64_end c64_20000; for s in c64_end c64_20000; do python3 score306.py rule $s; echo; done
