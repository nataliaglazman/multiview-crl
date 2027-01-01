#!/bin/bash
# Rehearsal on stage 447's made-up people (300 with measures, 80 new). First argument: a fresh folder outside the project.
set -eu
W=$1 S=$PWD D=out/burden_feasibility_20261102; mkdir "$W"
cd /data/natalia/stage447_trial/r1/checkout
A=$D/adni H=$W
export PYTHONPATH=$(sed -n 's/^export PYTHONPATH=//p' "$S/job467.sh" | sed "s,\$""D,$D,g;s,\$""H,$H,g;s,\$""A,$A,g")
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONWARNINGS=ignore XDG_CACHE_HOME=$W/cache MPLCONFIGDIR=$W/mpl
cp "$S/score467.py" "$S/recount467.py" "$W/"
cp "$S/../stage420/warm.py" "$W/"; ln -s "$(realpath "$S/../../reference")" "$W/reference"   # as stage 462's rehearsal: warm.py looks for the reference folder above itself
python - "$W" "$A" <<'PY'
import hashlib, json, re, sys
from pathlib import Path
import numpy as np
import score467 as S
W, src = map(Path, sys.argv[1:])
A = W / 'adni'; A.mkdir()
for d in ('stage384', 'stage418five', 'stage333', 'stage344', 'stage404', 'stage420'):
    (A / d).symlink_to((src / d).resolve())
(A / 'stage353/exports').mkdir(parents=True); (A / 'stage462/exports').mkdir(parents=True); (A / 'stage462/score').mkdir()
early = {}
for s in S.SEEDS:
    f = src / f'stage353/exports/final_s{s}_40000.npz'
    (A / 'stage353/exports' / f.name).symlink_to(f.resolve())
    z = dict(np.load(f)); r = np.random.default_rng(s)
    for q in ('train', 'val', 'test'):
        z[f'code_{q}'] = z[f'code_{q}'] + .1 * r.standard_normal(z[f'code_{q}'].shape).astype(np.float32)
    g = A / f'stage353/exports/final_s{s}_20000.npz'; np.savez(g, **z); early[s] = S.digest(g)[:12]
    z = dict(np.load(src / S.P.KINDS['b'][2](s))); f = A / S.LOCAL.format(s)
    z['meta'] = json.dumps(dict(run=f.stem, step=20000)); np.savez(f, **z)
    (A / f'stage462/DONE_local_s{s}').write_text(f'{S.digest(f)}  {f}\n')
t = (W / 'score467.py').read_text()
t = re.sub(r'^EARLY = .*$', f'EARLY = {early}', t, flags=re.M).replace('PEOPLE = (982, 272, 5)', 'PEOPLE = (300, 80, 5)').replace('W.HOWS, 256, .015', 'W.HOWS, 128, .015')  # 250 made-up training people cannot fill 256 components
(W / 'score467.py').write_text(t)
# what stage 462's own scoring would have saved for its small-matches networks, through its own functions
out = W / 'ref'; (out / 'local').mkdir(parents=True); (out / 'reads').mkdir()
for f in ('people.npz', 'own.npz'):
    (out / 'local' / f).symlink_to((A / 'stage418five/local' / f).resolve())
sys.path.insert(0, str(Path(src).parents[2] / 'none'))
p, ids = S.R.people_of(out, 'all'), np.load(A / 'stage384/ids.npy').astype(str)
print('made-up training people', sum(1 for _ in np.load(A / S.LOCAL.format(42))['ids_train']))
for s in S.SEEDS:
    S.J.save(out, f'k{s}', list(S.code_of(A, 'k', s, ids)[0]), p)
S.W.reads(out, [f'k{s}' for s in S.SEEDS], 6)
w = S.W.measures()
np.savez(A / 'stage462/score/groups.npz', **{f'k|{h}|{x}|{r}': S.draws_of(out, 'k', h, x, w[r]) for h in S.HOWS for x in ('whole', 'own') for r in w})
PY
# the whole program, and at the same time five spoilt runs that must each stop at their gate
run() { python "$W/score467.py" "$1" "$2" --jobs "$3" > "$2.log" 2>&1 && echo "$4: passed" || echo "$4: stopped, $(tail -n 1 "$2.log" | cut -c1-160)"; }
copy() { mkdir "$W/$1"; cp -rs "$A2"/* "$W/$1/"; }   # links to the made-up files, so one can be replaced
A2=$(realpath "$W/adni")
for x in other_file other_people old_reading; do copy $x; done
python - "$W" <<'PY'
import sys
from pathlib import Path
import numpy as np
import score467 as S
W = Path(sys.argv[1])
def again(f, change):
    z = dict(np.load(f)); change(z); f.unlink(); np.savez(f, **z)
again(W / 'other_file' / S.LOCAL.format(1), lambda z: z.update(code_test=z['code_test'] + 1e-3))
f = W / 'other_people' / S.LOCAL.format(1)
again(f, lambda z: z.update(ids_test=z['ids_test'][::-1]))
d = W / 'other_people/stage462/DONE_local_s1'; d.unlink(); d.write_text(S.digest(f) + '  x\n')
again(W / 'old_reading/stage462/score/groups.npz', lambda z: z.update({'k|side|whole|all': z['k|side|whole|all'] + 1e-3}))
PY
(run "$W/adni" "$W/score" 6 "whole program"; python "$W/recount467.py" "$W/score") &
run "$W/other_file" "$W/o1" 2 "gate 1, another file" &
run "$W/other_people" "$W/o2" 2 "gate 1, other people" &
run "$W/old_reading" "$W/o3" 2 "gate 3, stage 462 reads otherwise" &
wait
echo "TRIAL 467 END"
