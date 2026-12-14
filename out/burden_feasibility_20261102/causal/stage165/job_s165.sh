#!/bin/bash
# Stage 165 inside one CPU-only Run:ai job (rules in HANDOFF section 6, written 8 Dec 18:40; revision 1 at 18:46, after
# the first synthetic control failed and before any ADNI result). Reads stage 156's cached inputs and score, the 2 mm
# bank and the per-subject segmentations (all read only); writes only adni/stage165. Only readout.json (aggregates over
# subjects) is meant to leave the cluster.
#   bash out/burden_feasibility_20261102/stage165/job_s165.sh
set -euo pipefail
cd "$(dirname "$0")/../../.."
D=out/burden_feasibility_20261102
A=$D/adni
O=$A/stage165
SEGS=/nfs/home/nglazman/data/ADNI_synthseg_segs_mni
export PYTHONPATH=$D/stage165:$D/stage90:$D:out/regional_pilot_20261028/shim:.
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p "$O/logs"
echo "$(date '+%F %T') stage 165 on $(hostname)"
python -c "import crop_readout as S, region_adni as R, crop_gate as G
for m in (S, R, G):
    assert m.__file__.endswith('/stage165/' + m.__name__ + '.py'), m.__file__
print('crop_readout.py, region_adni.py and crop_gate.py, from stage165')"
echo "$(date '+%F %T') the readout"
python "$D/stage165/crop_readout.py" adni "$O/readout.json" "$A/stage156/work" "$A/stage156/score.json" \
    "$A/bank_n4_96" "$SEGS" --jobs 16 > "$O/logs/readout.log" 2>&1
if grep -qE '[0-9]{3}_S_[0-9]{3,5}' "$O/readout.json"; then echo "readout.json holds a subject ID"; exit 1; fi
echo "$(date '+%F %T') stage 165 DONE"
