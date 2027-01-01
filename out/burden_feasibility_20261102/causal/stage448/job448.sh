#!/bin/bash
# Stage 448 (rules: RULES.md). One processor job on saved layers, nothing is trained.   bash out/burden_feasibility_20261102/stage448/job448.sh
# Files with one row a person stay in adni/stage448/local and read. Always exits 0; the last line says how it ended. A pod that is started again keeps what is done.
set -uo pipefail
cd "$(dirname "$0")/../../.." || exit 0
D=out/burden_feasibility_20261102; A=$D/adni O=$D/adni/stage448 H=$D/stage448 J=${S448_JOBS:-30}
mkdir -p "$O/logs" "$O/local"
stop() { echo "$(date '+%F %T') JOB FAILED: $*"; exit 0; }
check() { [ "$(sha256sum "$1" 2> /dev/null | cut -c1-12)" = "$2" ] || stop "$1 is not the checked $2"; }
(cd "$H" && sha256sum -c --quiet frozen.sha256) || stop "a frozen file changed"
(cd "$D/stage434" && sha256sum -c --quiet frozen.sha256) || stop "a file of stage 434 changed"
(cd "$D/stage446" && sha256sum -c --quiet frozen.sha256) || stop "a file of stage 446 changed"
(cd "$A" && sha256sum -c --quiet "../stage448/layers.sha256") || stop "a saved layer changed"
check $D/stage406/read406.py 6a46f8b67c24
check $A/stage384/ids.npy 4536ed32a42e
check $D/stage371/measures371.json fc3a1a5683bf
check $D/stage361/group_regions.py 164f3dff5a57
check $D/stage156/measure_names.json f77dc4947c20
check $A/stage361/score.json 7ee0d0025509
check $A/stage434/local/people.npz 1cac7379a86a
check $A/stage330/joined/F16_s42.npz 8e14e1679c13
check $A/stage330/joined/F16_s1.npz 728fb4f9e34c
check $A/stage330/joined/F16_s2.npz 7fa6fdb5dec1
check $A/stage352/joined/Ap_s42.npz ce88f95a1a57
check $A/stage330/joined/U16_s42.npz d0da07a69058
check $A/stage330/joined/U16_s1.npz 5e349db28e39
check $A/stage330/joined/U16_s2.npz c6345491ec8e
check $A/stage115/vendor/causallearn/utils/PCUtils/SkeletonDiscovery.py ef41baac36a2
check $D/stage400/read400.py 3bec8d4ddf11
check $D/stage384/read384.py 1a04d9eb9c43
check $A/stage115/vendor/causallearn/search/ConstraintBased/PC.py c2f4736f4c2f
check $A/stage115/vendor/causallearn/utils/cit.py 0d3db1108398
check $D/bank.py 36221d298b6e
check $D/batch_price.py ead7857f3630
check $D/code_audit.py c969414df558
check $D/compress_code.py a3d8aa6cd998
check $D/detector.py aefba144856e
check $D/holds.py a81934a9648d
check $D/own_directions.py 7cc3ba0df049
check $D/residual.py a77c6515dc4f
check $D/stage187/added_value.py 87aa5e98256d
check $D/stage187/adni_anchors.py da8b2c4ebbc8
check $D/stage187/adni_audit.py c9dd99300fd3
check $D/stage187/adni_confounding.py d63605f56b51
check $D/stage187/biomarker_graph.py b1cf8e46d59c
check $D/stage187/both_views.py e936a4107855
check $D/stage187/code_to_code.py 161ddf192cb7
check $D/stage187/diagnosis.py f8d68219d7dd
check $D/stage187/leftover_tests.py 51b4f2e4ca55
check $D/stage187/measure_names.json f77dc4947c20
check $D/stage187/more_labels.py d340517cffae
check $D/stage187/name_content.py fcbf9d40fcc7
check $D/stage187/new_labels.py 44c450facc6a
check $D/stage187/own_parts.py 11daf0021267
check $D/stage187/recross.py 857090ee660a
check $D/stage187/shared_measures.py bc51d9a6b49d
check $D/stage187/swap_tests.py e37c6a4771c6
check $D/stage187/verify.py 2a21e3adeca0
check $D/stage187/width.py ffd8cc89842d
check $D/stage208/subfields208.py 107333f0ee06
check $D/stage251/score251.py ed7f0c2d2c2e
check $D/stage260/score260.py 1b4d75bfdf3e
check $D/stage281/core281.py f670bf5e227f
check $D/stage281/score281.py 89e58ef37959
check $D/stage304/quick/bias304.py cc98d4b877ca
check $D/stage304/quick/both304.py 584935bd9093
check $D/stage304/quick/measures.json f6a3ac45b780
check $D/stage305/score305.py 2eef42049537
check $D/stage318/bias318.py eb2d752aa960
check $D/stage318/check318.py a7fa03d81427
check $D/stage318/why318.py 35f93aa4ae4f
check $D/stage323/codes323.py 50e7d3a457ff
check $D/stage323/ways323.py ea50b8780fe6
check $D/stage328/codes328.json 1707afa15d5f
check $D/stage328/pairs328.py 386e21a22dca
check $D/stage328/sets328.json f2f050b216f6
check $D/stage331/check331.py f563e5b7d1c2
check $D/stage331/graph331.py 7626005d9ff5
check $D/stage331/pc331.py 4fc3b20ba72f
check $D/stage339/one339.py 4eee152d8eee
check $D/stage344/fair344.py 315943a53d50
check $D/stage90/chart_check.py 978d7496f9c3
check $D/stage90/panel_check.py 92e7c6423f08
check $D/stage90/pool_check.py 2f8b736fe7ea
check $D/warm.py 69506dc92387
check eval/causal/latent_causal_discovery.py f32003e50618
check eval/causal/run_causal_recovery.py 5bfb00983f16
check eval/causal/tabular_discovery.py 0b0a034587e9
check eval/causal/tabular_scm.py 47f552f1880c
check $D/stage371/all371.py 0f692bf4f4da
check $D/stage376/score376.py 7ccfcb7f4e25
check $D/stage376/codes376.json 222ceebf4c4a
check $D/stage376/groups376.json a49588206a37
check $D/stage375/score375.py 1774bc6d70c7
check $D/stage317/plain317.py 86b931499eba
check $D/stage330/maps330.npz 2b634e72aabc
check $A/stage212/parcels212.npz 9d7f0db99139
check $A/stage384/local/people.npz ed14c1d7d228
check $A/stage400/local/people.npz bebf1406eace
export CUDA_VISIBLE_DEVICES= PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore PYTHONDONTWRITEBYTECODE=1 MALLOC_MMAP_MAX_=0 MALLOC_TRIM_THRESHOLD_=100000000000
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH=$H:$D/stage446:$D/stage434:$D/stage361:$D/stage406:$D/stage400:$D/stage384:$D/stage376:$D/stage371:$D/stage375:$D/stage344:$D/stage339:$D/stage328:$D/stage331:$D/stage323:$D/stage318:$D/stage317:$D/stage305:$D/stage304/quick:$D/stage281:$D/stage260:$D/stage251:$D/stage187:$D/stage208:$D/stage90:$D:out/regional_pilot_20261028/shim:.:$A/stage115/vendor
echo "$(date '+%F %T') START stage 448 on $(hostname); rules sha256 $(sha256sum "$H/RULES.md" | cut -c1-12)"
[ -e "$A/logs/stage446.log" ] && tail -n 1 "$A/logs/stage446.log" | grep -q "JOB DONE" || stop "stage 446 is not complete"
step() {
    [ -e "$O/logs/$1.done" ] && return
    if [ "$1" = again ] || [ "$1" = why ]; then python "$H/${1}448.py" "$O" --adni "$A" > "$O/logs/$1.log" 2>&1
    else python "$H/inner448.py" "$1" "$O" --adni "$A" --jobs "$J" > "$O/logs/$1.log" 2>&1; fi || stop "$1: $(tail -n 1 "$O/logs/$1.log" | cut -c1-250)"
    touch "$O/logs/$1.done"
    echo "$(date '+%F %T') $1: $(tail -n 2 "$O/logs/$1.log" | tr '\n' ' ' | cut -c1-500)"
}
for s in kernels cuts repeat whole words again brain reading choose known places style real result; do step $s; done
(step why) | sed "s/JOB FAILED/the follow-up failed (the rest stands)/"  # described only
n=$(cat "$O"/*.json "$O"/logs/*.log 2> /dev/null | grep -a -c -E '[0-9]{3}_S_[0-9]{3,5}' || true)
[ "$n" = 0 ] || stop "the outputs hold a subject ID ($n lines)"
echo "$(date '+%F %T') JOB DONE"
