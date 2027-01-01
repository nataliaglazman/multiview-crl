#!/bin/bash
# Stage 349 (rules: causal/stage349/NOTES.md), one CPU job, nothing is trained: what the labelled reader measures of the four tiny spots for every person, the bias left after
# each way of adjusting, the rules, and the second program. Written by make_job349.py. Writes adni/stage349/: group results only; what is measured per person stays in the pod's
# /tmp and goes with it. It refuses to finish if an output holds a subject ID. Always exits 0, because a non-zero exit makes Run:ai start the pod again; the last line says how
# it ended. A pod that is started again keeps the parts that are done.
#   bash out/burden_feasibility_20261102/stage349/job_tiny349.sh
set -uo pipefail
cd "$(dirname "$0")/../../.." || exit 0
D=out/burden_feasibility_20261102; A=$D/adni O=$D/adni/stage349 S=$D/stage349
JOBS=${S349_JOBS:-16}  # two threads each
stop() { echo "$(date '+%F %T') JOB FAILED: $*"; exit 0; }
check() { [ "$(sha256sum "$1" 2> /dev/null | cut -c1-12)" = "$2" ] || stop "$1 is not the checked $2"; }
check data/__init__.py e3b0c44298fc
check data/adni_demographics.py 546cf2e596fd
check data/cluster_batches.py d1f90249137a
check data/datasets.py 0e4084a1a735
check data/splits.py 278df6feb95c
check eval/__init__.py e3b0c44298fc
check eval/adni/__init__.py e3b0c44298fc
check eval/adni/encoder_alignment.py dc3fdc8ec771
check eval/adni/encoder_modality_gap.py bf884c153553
check eval/adni/encoder_probes.py 508da36a343b
check eval/causal/__init__.py e3b0c44298fc
check eval/causal/latent_causal_discovery.py f32003e50618
check eval/causal/run_causal_recovery.py 5bfb00983f16
check eval/metrics/__init__.py e3b0c44298fc
check eval/metrics/cross_reconstruction.py a78370ae12f0
check eval/metrics/dci.py 3501aa70807b
check models/__init__.py e3b0c44298fc
check models/attention_pool.py a5a946f4c35f
check models/conv_footprint.py 452d20c1fa5d
check models/dense_readout.py 156ce2a0aa70
check models/keypoint_pool.py e7887744a294
check models/moment_pool.py 1106ab020511
check models/multiview_encoder.py 52be1abcaf37
check models/normative_residual.py da084150bcff
check models/patch_distribution.py edfe86235dfc
check models/resnet3d.py 7a300d846c29
check models/vector_prediction.py 6b66bea8b776
check out/burden_feasibility_20261102/adni/stage343/place.json 011c61a50454
check out/burden_feasibility_20261102/adni/stage343/read.json 9ca6c43e430b
check out/burden_feasibility_20261102/bank.py 36221d298b6e
check out/burden_feasibility_20261102/batch_price.py ead7857f3630
check out/burden_feasibility_20261102/code_audit.py c969414df558
check out/burden_feasibility_20261102/compress_code.py a3d8aa6cd998
check out/burden_feasibility_20261102/holds.py a81934a9648d
check out/burden_feasibility_20261102/own_directions.py 7cc3ba0df049
check out/burden_feasibility_20261102/stage187/adni_anchors.py da8b2c4ebbc8
check out/burden_feasibility_20261102/stage187/code_to_code.py 161ddf192cb7
check out/burden_feasibility_20261102/stage222/warm.py 1ce1815b5411
check out/burden_feasibility_20261102/stage251/score251.py ed7f0c2d2c2e
check out/burden_feasibility_20261102/stage260/score260.py 1b4d75bfdf3e
check out/burden_feasibility_20261102/stage281/core281.py f670bf5e227f
check out/burden_feasibility_20261102/stage281/score281.py 89e58ef37959
check out/burden_feasibility_20261102/stage304/quick/bias304.py cc98d4b877ca
check out/burden_feasibility_20261102/stage304/quick/both304.py 584935bd9093
check out/burden_feasibility_20261102/stage305/score305.py 2eef42049537
check out/burden_feasibility_20261102/stage318/bias318.py eb2d752aa960
check out/burden_feasibility_20261102/stage318/check318.py a7fa03d81427
check out/burden_feasibility_20261102/stage318/why318.py 35f93aa4ae4f
check out/burden_feasibility_20261102/stage323/ways323.py ea50b8780fe6
check out/burden_feasibility_20261102/stage330/maps330.npz 2b634e72aabc
check out/burden_feasibility_20261102/stage330/window330.py 4ae52d88c660
check out/burden_feasibility_20261102/stage340/again340.py f8fbf1dfc454
check out/burden_feasibility_20261102/stage340/spot340.py 3c23bb5a72d7
check out/burden_feasibility_20261102/stage343/spots343.py 88c5921f8e9f
check out/burden_feasibility_20261102/stage345/score345.py 50ed14697e87
check out/burden_feasibility_20261102/stage345/spots345.py 224751617e1e
check out/burden_feasibility_20261102/stage349/recount349.py 6600ccbdcdb3
check out/burden_feasibility_20261102/stage349/tiny349.py 5bb4474d4819
check out/burden_feasibility_20261102/stage90/chart_check.py 978d7496f9c3
check out/burden_feasibility_20261102/stage90/panel_check.py 92e7c6423f08
check out/burden_feasibility_20261102/stage90/pool_check.py 2f8b736fe7ea
check out/regional_pilot_20261028/shim/lpips/__init__.py 95a560347528
check training/__init__.py e3b0c44298fc
check training/encoder_args.py 689855cc635b
check training/losses.py c531fdbf5da9
check training/main_conv_synthetic.py 8ba46f033682
check utils/encoder_runtime.py 6fd4aa136c39
check utils/helper.py 09cbc5218c94
check utils/utils.py dc3426e90778
[ -e "$O/DONE" ] && { echo "$(date '+%F %T') JOB DONE tiny (before this start)"; exit 0; }
[ -e "$A/stage345/DONE_score" ] || stop "stage 345 is not scored"
echo "$(date '+%F %T') START stage 349 on $(hostname)"
export PYTHONPATH=$S:$D/stage345:$D/stage343:$D/stage340:$D/stage330:$D/stage323:$D/stage318:$D/stage304/quick:$D/stage317:$D/stage305:$D/stage281:$D/stage260:$D/stage222:$D/stage251:$D/stage187:$D/stage288:$D/stage90:$D:out/regional_pilot_20261028/shim:.
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PYTHONWARNINGS=ignore OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 A O S
python - tiny349=stage349 score345=stage345 spots345=stage345 spots343=stage343 spot340=stage340 again340=stage340 window330=stage330 ways323=stage323 bias304=quick both304=quick core281=stage281 score260=stage260 score305=stage305 code_to_code=stage187 panel_check=stage90 adni_anchors=stage187 <<'END' || stop "a module comes from another place"
import importlib, sys
for m, d in (x.split("=") for x in sys.argv[1:]):
    f = importlib.import_module(m).__file__
    assert f.split("/")[-2] == d, (m, f)
END
mkdir -p "$O/parts" "$O/logs"
rm -f "$O"/parts/*.tmp.npz
T=$(mktemp -d "${TMPDIR:-/tmp}/stage349.XXXXXX") || stop "no folder in /tmp"
export T
trap 'rm -rf "$T"' EXIT
OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 MKL_NUM_THREADS=16 python $S/tiny349.py readings "$T/readings.npz" "$O/reader.json" --adni $A --place $A/stage343/place.json --reads $A/stage343/read.json \
    > "$O/logs/readings.log" 2>&1 || stop "the labelled reader: $(tail -n 1 "$O/logs/readings.log" | cut -c1-200)"
echo "$(date '+%F %T') the labelled reader has read everyone"
list=$(python $S/tiny349.py list) || stop "no list of parts"
[ "$(wc -l <<< "$list")" = 69 ] || stop "$(wc -l <<< "$list") parts instead of 69"
one() { [ -e "$O/parts/$1.npz" ] && return; python "$S/tiny349.py" bias "$O/parts/$1.tmp.npz" "$1" --adni "$A" --readings "$T/readings.npz" > "$O/logs/bias_$1.log" 2>&1 && mv "$O/parts/$1.tmp.npz" "$O/parts/$1.npz"; }
export -f one
xargs -P "$JOBS" -I{} bash -c 'one {}' <<< "$list"
for p in $list; do [ -e "$O/parts/$p.npz" ] || stop "part $p: $(tail -n 1 "$O/logs/bias_$p.log" | cut -c1-200)"; done
echo "$(date '+%F %T') the 69 parts are done"
python $S/tiny349.py rule "$O/result.json" --parts "$O/parts" --group "$O/reader.json" > "$O/rule.txt" 2> "$O/logs/rule.log" || stop "rule: $(tail -n 1 "$O/logs/rule.log" | cut -c1-200)"
if grep -q '^NOTHING IS READ' "$O/rule.txt"; then cat "$O/rule.txt"; stop "a gate does not pass"; fi
OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 MKL_NUM_THREADS=16 PYTHONPATH= python $S/recount349.py "$O/result.json" --adni $A --readings "$T/readings.npz" > "$O/logs/recount.log" 2>&1
grep -qx 'RECOUNT DONE' "$O/logs/recount.log" || { tail -n 5 "$O/logs/recount.log" | cut -c1-300; stop "the second program does not agree"; }
[ "$(cat "$O"/*.json "$O"/rule.txt "$O"/logs/*.log | grep -a -c -E '[0-9]{3}_S_[0-9]{3,5}')" = 0 ] || stop "an output holds a subject ID"
touch "$O/DONE"
echo "$(date '+%F %T') JOB DONE tiny"
