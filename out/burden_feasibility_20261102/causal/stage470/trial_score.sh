#!/bin/bash
# Fresh names and reads over the synthetic stage 462 trial, reusing only its simulated bias results.
set -eu
S=$PWD W=$1 V=$2 D=out/burden_feasibility_20261102
mkdir "$W"
cp ../stage420/warm.py "$W/"
ln -s "$(realpath ../../reference)" "$W/reference"
cd /data/natalia/stage447_trial/r1/checkout
A=$D/adni H=$W
export PYTHONPATH=$(sed -n 's/^export PYTHONPATH=//p' "$S/job_score.sh" | sed "s,\$""D,$D,g;s,\$""H,$H,g;s,\$""A,$A,g")
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONWARNINGS=ignore
sed 's/(982, 272, 5)/(300, 80, 5)/' "$S/score470.py" > "$W/score470.py"
python - "$W" "$V" <<'PY'
from pathlib import Path
import numpy as np,json,sys
import score470 as S
W,V=map(Path,sys.argv[1:])
A=W/'adni'
A.mkdir()
for d in ['stage384','stage418five','stage333','stage344','stage420','stage447']:
    (A/d).symlink_to((V/'adni'/d).resolve())
for folder in ('logs','curves','exports'):
    (A/'stage470'/folder).mkdir(parents=True)
for k in ('bias','reference/bias'):
    (W/'out'/k).mkdir(parents=True)
    for f in (V/'result/bias').glob('*.npz'):
        (W/'out'/k/f.name).symlink_to(f)
ref=S.prior.KINDS['o'][2]
S.config()
for k,name in S.ARMS.items():
    for s in S.SEEDS:
        src=V/'adni'/ref(s) if k=='o' else next((V/'adni/stage462/exports').glob(f'*{name}462*_s{s}_step*'))
        z=dict(np.load(src))
        dest=A/S.prior.KINDS[k][2](s)
        z['meta']=json.dumps(dict(run=dest.stem,step=20000))
        np.savez(dest,**z)
        for folder,ext in [('logs','log'),('curves','json')]:
            (A/f'stage470/{folder}/{name}_s{s}.{ext}').symlink_to(V/f'adni/stage462/{folder}/auto_s{s}.{ext}')
PY
python "$W/score470.py" "$W/adni" "$W/out" --jobs 5
python "$S/recount.py" "$W/out"
