#!/bin/bash
# Stage 355: brain volume read from the pilot's codes (volume355.py), described only. One CPU job, always exits 0.
cd "$(dirname "$0")/../../.." || exit 0
D=out/burden_feasibility_20261102; A=$D/adni H=$D/stage355 O=$D/adni/stage355
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PYTHONWARNINGS=ignore OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 MKL_NUM_THREADS=16
export PYTHONPATH=$H:$D/stage345:$D/stage343:$D/stage340:$D/stage330:$D/stage317:$D/stage305:$D/stage281:$D/stage260:$D/stage222:$D/stage251:$D/stage187:$D/stage288:$D/stage90:$D:out/regional_pilot_20261028/shim:.
echo "$(date '+%F %T') START volume on $(hostname)"
python $H/volume355.py $O/volume.json nospot_S_s42 nospot_Q_s42 con_32 ae_32 con_32x4 ae_32x4 --adni $A > $O/logs/volume.log 2>&1
echo "$(date '+%F %T') VOLUME ENDED: $(tail -n 1 $O/logs/volume.log | cut -c1-200)"
