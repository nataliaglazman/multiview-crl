#!/bin/bash
# Stage 384 (rules: causal/stage384/NOTES.md), the first CPU job: readings, gates, recount. Nothing is trained; written by make_jobs384.py.
# Files with one row a person stay in adni/stage384 on the cluster. Always exits 0 (a non-zero exit makes Run:ai start the pod again); the last line says how it ended. A pod that is
# started again keeps the pieces that are done.
set -uo pipefail
cd "$(dirname "$0")/../../.." || exit 0
export D=out/burden_feasibility_20261102
export A=$D/adni O=$D/adni/stage384 H=$D/stage384
stop() { echo "$(date '+%F %T') JOB FAILED: $*"; exit 0; }
check() { # FILE SHA
    [ "$(sha256sum "$1" 2> /dev/null | cut -c1-12)" = "$2" ] || stop "$1 is not the checked $2"
}
clean() { # refuse an output that names a person
    local n; n=$(cat "$@" 2> /dev/null | grep -a -c -E '[0-9]{3}_S_[0-9]{3,5}' || true)
    [ "$n" = 0 ] || stop "the outputs hold a subject ID ($n lines)"
}
check $A/bank_n4_64/manifest.csv 23f7a76184c5
check $A/stage105/anchors.csv 9b483b2b54c1
check $A/stage115/vendor/causallearn/search/ConstraintBased/PC.py c2f4736f4c2f
check $A/stage115/vendor/causallearn/utils/PCUtils/SkeletonDiscovery.py ef41baac36a2
check $A/stage115/vendor/causallearn/utils/cit.py 0d3db1108398
check $A/stage138/freesurfer.csv c121d1fd11f4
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
check $D/stage371/measures371.json fc3a1a5683bf
check $D/stage376/score376.py 7ccfcb7f4e25
check $D/stage376/codes376.json 222ceebf4c4a
check $D/stage376/groups376.json a49588206a37
check $H/rules_frozen.md 130478c69026
check $H/read384.py 1a04d9eb9c43
check $H/recount384.py 248f994ec9a1
check $D/stage375/score375.py 1774bc6d70c7
check $D/stage317/plain317.py 86b931499eba
check $D/stage330/maps330.npz 2b634e72aabc
check $A/stage212/parcels212.npz 9d7f0db99139
check $A/stage330/joined/F16_s42.npz 8e14e1679c13
check $A/stage330/joined/F16_s1.npz 728fb4f9e34c
check $A/stage330/joined/F16_s2.npz 7fa6fdb5dec1
check $A/stage352/joined/Ap_s42.npz ce88f95a1a57
check $A/stage375/joined/V_s0.npz 704bb37af7ff
check $A/stage330/joined/F64at512_s42.npz aa1cb5c536ef
check $A/stage330/joined/F64_s42.npz ff7903d53ffa
mkdir -p "$O/logs" || stop "no folder"
export PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore PYTHONDONTWRITEBYTECODE=1
export MALLOC_MMAP_MAX_=0 MALLOC_TRIM_THRESHOLD_=100000000000  # keeps freed memory for the next piece; speed only
echo "$(date '+%F %T') START stage 384 read on $(hostname); rules sha256 $(sha256sum "$H/rules_frozen.md" | cut -c1-64)"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
export PYTHONPATH=$H:$D/stage376:$D/stage371:$D/stage375:$D/stage344:$D/stage339:$D/stage328:$D/stage331:$D/stage323:$D/stage318:$D/stage317:$D/stage305:$D/stage304/quick:$D/stage281:$D/stage260:$D/stage251:$D/stage187:$D/stage208:$D/stage90:$D:out/regional_pilot_20261028/shim:.:$A/stage115/vendor
python - <<'END' || stop "a module comes from another place"
import importlib

for m, d in {'read384': 'stage384', 'score376': 'stage376', 'all371': 'stage371', 'score375': 'stage375', 'plain317': 'stage317', 'fair344': 'stage344', 'one339': 'stage339', 'pairs328': 'stage328', 'ways323': 'stage323', 'score305': 'stage305', 'bias304': 'quick', 'both304': 'quick', 'core281': 'stage281', 'score281': 'stage281', 'code_to_code': 'stage187', 'swap_tests': 'stage187', 'panel_check': 'stage90', 'score260': 'stage260'}.items():
    f = importlib.import_module(m).__file__
    assert f.split("/")[-2] == d, (m, f)
END
FLAGS="--adni $A --bank2 $A/bank_n4_96 --anchors $A/stage105/anchors.csv --freesurfer $A/stage138/freesurfer.csv --manifest $A/bank_n4_64/manifest.csv --demographics $A/stage112b/demographics.csv --apoe $A/stage112b/apoe.csv --plasma $A/stage115/upenn_plasma.csv --mmse $A/stage115/mmse.csv --tables146 $A/stage146/tables --tables173 $A/stage173/tables --ashs $A/stage208/tables/ADNI_PICSLASHS_14Dec2026.csv"
export FLAGS
saved() { for h in T1 FLAIR side; do for i in $(seq 0 17); do echo "$A/$1_${h}_$i.npz"; done; done; }
[ "$(cat $(saved stage371/parts/bias_F16) | sha256sum | cut -c1-12)" = "fa43eff79481" ] || stop "stage 371's saved parts of F16"
step() { # NAME COMMAND ARGS...
    local name=$1; shift
    python "$H/read384.py" "$@" > "$O/logs/$name.log" 2>&1 || stop "$name: $(grep -v '^ARM\|^GRAM\|^BIAS' "$O/logs/$name.log" | tail -n 1 | cut -c1-250)"
    echo "$(date '+%F %T') $name: $(tail -n 1 "$O/logs/$name.log" | cut -c1-900)"
}
[ "$(cat $(for h in T1 FLAIR side; do for i in $(seq 0 17); do echo "$A/stage371/parts/bias_Ap_${h}_$i.npz"; done; done) | sha256sum | cut -c1-12)" = "1571ba068b7f" ] || stop "stage 371's saved parts of Ap"
[ "$(cat $(saved stage376/parts/bias_FV) | sha256sum | cut -c1-12)" = "39f086204ab4" ] || stop "stage 376's saved parts of FV"
step prepare prepare "$O" --jobs 14 $FLAGS
step grams grams "$O" --adni "$A" --jobs 10
step gate_arms arms "$O" --set all --which gate --jobs 14
step gates gates "$O" --adni "$A"
step arms arms "$O" --set all --which rest --jobs 14
step scanner arms "$O" --set cov --which passed --jobs 14
step join join "$O"
mkdir -p "$O/fits"
for x in RS RV RR R L; do for r in 0 1 2; do echo "$x $r"; done; done > "$O/logs/fits.txt"
for x in AM AD S V M D; do echo "$x 0"; done >> "$O/logs/fits.txt"
again() { [ -s "$O/fits/$1_$2.npy" ] || python "$H/recount384.py" fit "$O" "$A" "$1" "$2" "$O/fits/$1_$2.npy"; }
export -f again
xargs -P 8 -L 1 bash -c 'again "$@"' _ < "$O/logs/fits.txt" > "$O/logs/fits.log" 2>&1 || stop "recount: $(tail -n 1 "$O/logs/fits.log" | cut -c1-200)"
python "$H/recount384.py" compare "$O" > "$O/logs/again.log" 2>&1
[ -s "$O/again.json" ] || stop "recount: $(tail -n 1 "$O/logs/again.log" | cut -c1-200)"
echo "$(date '+%F %T') $(tail -n 1 "$O/logs/again.log" | cut -c1-600)"
step rule rule "$O" --again "$O/again.json"
clean "$O"/*.json "$O/rule.txt" "$O"/logs/*.log
echo "$(date '+%F %T') JOB DONE reading"
