#!/bin/bash
# Stage 345 (rules: causal/stage345/NOTES.md), one CPU job after the training: the amount read from the codes of every saved step, the rules, the recount. Nothing is trained.
# Written by make_score345.py. Writes adni/stage345/: group results only; it refuses to finish if an output holds a subject ID. Always exits 0, because a non-zero exit makes
# Run:ai start the pod again; the last line says how it ended. A pod that is started again keeps the parts that are done.
#   bash out/burden_feasibility_20261102/stage345/job_score345.sh
set -uo pipefail
cd "$(dirname "$0")/../../.." || exit 0
D=out/burden_feasibility_20261102; A=$D/adni O=$D/adni/stage345 S=$D/stage345
JOBS=${S345_JOBS:-24}  # one thread each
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
check out/burden_feasibility_20261102/stage305/score305.py 2eef42049537
check out/burden_feasibility_20261102/stage330/window330.py 4ae52d88c660
check out/burden_feasibility_20261102/stage340/again340.py f8fbf1dfc454
check out/burden_feasibility_20261102/stage340/spot340.py 3c23bb5a72d7
check out/burden_feasibility_20261102/stage343/spots343.py 88c5921f8e9f
check out/burden_feasibility_20261102/stage345/recount345.py 8aac0f8b58df
check out/burden_feasibility_20261102/stage345/score345.py 50ed14697e87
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
[ -e "$O/DONE_score" ] && { echo "$(date '+%F %T') JOB DONE score (before this start)"; exit 0; }
[ -e "$O/DONE_plant" ] || stop "the spots are not drawn"
for s in 42 1 2 3 4; do for c in sharp_alike blurred_alike sharp_random blurred_random; do [ -e "$O/DONE_${c}_s$s" ] || stop "$c seed $s is not trained"; done; done
echo "$(date '+%F %T') START stage 345, the scoring, on $(hostname)"
export PYTHONPATH=$S:$D/stage343:$D/stage340:$D/stage330:$D/stage317:$D/stage305:$D/stage281:$D/stage260:$D/stage222:$D/stage251:$D/stage187:$D/stage288:$D/stage90:$D:out/regional_pilot_20261028/shim:.
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PYTHONWARNINGS=ignore OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 A O S
mkdir -p "$O/parts" "$O/logs"
rm -f "$O"/parts/*.tmp.npz
list=$(python $S/score345.py list) || stop "no list of parts"
[ "$(wc -l <<< "$list")" = 24 ] || stop "$(wc -l <<< "$list") parts instead of 24"
one() { [ -e "$O/parts/$1.npz" ] && return; python "$S/score345.py" read "$O/parts/$1.tmp.npz" "$1" --adni "$A" > "$O/logs/read_$1.log" 2>&1 && mv "$O/parts/$1.tmp.npz" "$O/parts/$1.npz"; }
export -f one
xargs -P "$JOBS" -I{} bash -c 'one {}' <<< "$list"
for p in $list; do [ -e "$O/parts/$p.npz" ] || stop "part $p: $(tail -n 1 "$O/logs/read_$p.log" | cut -c1-200)"; done
echo "$(date '+%F %T') the 24 parts are read"
python $S/score345.py rule "$O/result.json" --adni $A --parts "$O/parts" --reads ${S345_READS:-$A/stage343/read.json} --plant "$O/plant.json" > "$O/rule.txt" 2> "$O/logs/rule.log" || stop "rule: $(tail -n 1 "$O/logs/rule.log" | cut -c1-200)"
if grep -q '^NOTHING IS READ' "$O/rule.txt"; then cat "$O/rule.txt"; stop "a gate does not pass"; fi
python $S/recount345.py "$O/result.json" --adni $A --procs "$JOBS" > "$O/logs/recount.log" 2>&1
grep -qx 'RECOUNT AGREES' "$O/logs/recount.log" || { tail -n 5 "$O/logs/recount.log" | cut -c1-300; stop "the recount disagrees"; }
[ "$(cat "$O"/result.json "$O"/rule.txt "$O"/logs/*.log "$O"/curves/*.json | grep -a -c -E '[0-9]{3}_S_[0-9]{3,5}')" = 0 ] || stop "an output holds a subject ID"
touch "$O/DONE_score"
echo "$(date '+%F %T') JOB DONE score"
