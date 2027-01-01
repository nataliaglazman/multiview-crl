#!/bin/bash
# Pipes rows_on_cluster.py to the login node with the runs' draws (parcel_rows.py's own: rng 0, five codes in its order).   bash run.sh > out.txt
cd "$(dirname "$0")" && { /home/ng24/miniconda3/envs/monai_env/bin/python -c "
import numpy as np, json
r = np.random.default_rng(0); J = {k: r.integers(0, 3, (1000, 3)).tolist() for k in ('Ra', 'Ab', 'Rb', 'Fa', 'Fb')}
print('DRAWS =', json.dumps(J))"; cat rows_on_cluster.py; } | ssh -o BatchMode=yes aicheadnode "nice -n 10 /usr/bin/python3 -"
