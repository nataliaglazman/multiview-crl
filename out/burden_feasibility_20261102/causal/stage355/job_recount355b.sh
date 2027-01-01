#!/bin/bash
# Stage 355: the second program of the check on its own (recount355.py unchanged), 1 thread in place of 16, with a line on where it stands every 2 minutes. Writes recount3.log only.
cd "$(dirname "$0")/../../.." || exit 0
D=out/burden_feasibility_20261102; A=$D/adni O=$D/adni/stage355
[ "$(sha256sum $D/stage355/recount355.py | cut -c1-12)" = af1191f1d474 ] || { echo "another recount355.py"; exit 0; }
export PYTHONPATH=$D/stage355 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
echo "$(date '+%F %T') START on $(hostname); load $(cut -d' ' -f1-3 /proc/loadavg)"
for t in 1 4 16; do OMP_NUM_THREADS=$t OPENBLAS_NUM_THREADS=$t MKL_NUM_THREADS=$t timeout 120 python -c "
import time, numpy as np
from scipy.linalg import lu_factor
x = np.random.default_rng(0).standard_normal((900, 900)); lu_factor(x); t = time.time()
for _ in range(10): lu_factor(x)
print('threads $t: one LU of 900 takes', round((time.time() - t) / 10, 4), 's')"; done
python - "$O/place.json" "$O/read.json" "$O/draw" --adni $A --procs 16 > "$O/logs/recount3.log" 2>&1 <<'P'
import faulthandler, recount355
faulthandler.dump_traceback_later(120, repeat=True)
recount355.main()
P
echo "$(date '+%F %T') RECOUNT ENDED: $(tail -n 1 "$O/logs/recount3.log" | cut -c1-200)"
