#!/bin/bash
# Read only existing synthetic fixtures. First argument is a dedicated, fresh output directory.
set -eu
W=$1 S=$PWD D=out/burden_feasibility_20261102
mkdir "$W"
export XDG_CACHE_HOME=$W/cache MPLCONFIGDIR=$W/mpl
cp ../stage420/warm.py "$W/"
ln -s "$(realpath ../../reference)" "$W/reference"
cd /data/natalia/stage447_trial/r1/checkout
A=$D/adni H=$W
export PYTHONPATH=$(sed -n 's/^export PYTHONPATH=//p' "$S/job_score.sh" | sed "s,\$""D,$D,g;s,\$""H,$H,g;s,\$""A,$A,g")
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONWARNINGS=ignore
sed 's/(982, 272, 5)/(300, 80, 5)/' "$S/score462.py" > "$W/score462.py"
python - "$W" "$A" <<'PY'
from pathlib import Path
import numpy as np,json,sys
import score462 as S
S.config()
W,src=map(Path,sys.argv[1:])
A=W/'adni'
A.mkdir()
for d in ['stage384','stage418five','stage333','stage344']:
    (A/d).symlink_to((src/d).resolve())
(A/'stage420').mkdir()
(A/'stage420/exports').symlink_to((src/'stage420/exports').resolve())
(A/'stage447/now').mkdir(parents=True)
w=S.own.measures()
for folder in ('logs','curves','exports'):
    (A/'stage462'/folder).mkdir(parents=True)
for k in S.CONTROL:
    for s in S.SEEDS:
        z=dict(np.load(src/S.prior.KINDS['b'][2](s)))
        dest=A/S.prior.KINDS[k][2](s)
        z['meta']=json.dumps(dict(run=dest.stem,step=20000))
        np.savez(dest,**z)
        name=f"{S.ARMS[k]}_s{s}"
        (A/f'stage462/logs/{name}.log').write_text('neighbours462 example\n'+''.join(f'ratio462 {t} 3.5 3.5\n' for t in range(50)))
        (A/f'stage462/curves/{name}.json').write_text(json.dumps(dict(curve=[dict(small=dict(validation=dict(right=.5),training=dict(right=.6)))])))
out=W/'ref'
(out/'local').mkdir(parents=True)
(out/'bias').mkdir()
(out/'local/people.npz').symlink_to(A/'stage418five/local/people.npz')
S.prior.codes(out,A,'o')
(out/'reads').mkdir()
(out/'local/own.npz').symlink_to(A/'stage418five/local/own.npz')
S.own.reads(out,[f'o{s}' for s in S.SEEDS],4)
draws={f'o|{h}|{r}':S.values(out,'o',h,'own',w[r]) for r in w for h in S.own.HOWS}
np.savez(A/'stage447/now/draws.npz',**draws)
from joblib import Parallel,delayed
Parallel(n_jobs=3)(delayed(S.bias_one)(out,f'o{s}') for s in S.SEEDS)
np.savez(A/'stage420/bias_draws.npz',groups=['253, families alike'],**{'a_'+k:np.stack([np.load(out/f'bias/o{s}_0_side.npz')[k]@w['all'] for s in S.SEEDS])[:,:,None] for k in ('usual','bias')})
PY
python "$W/score462.py" "$W/adni" "$W/result" --jobs 6
