#!/bin/bash
# Stage 376 (rules: causal/stage376/NOTES.md): bias left by the combined region code, from saved codes. ONE CPU job, nothing trained; written by make_job376.py.
# Writes adni/stage376/: group results only; it refuses to finish if an output holds a subject ID. Always exits 0 (a non-zero exit makes Run:ai start the pod again); the last line says
# how it ended. A pod that is started again keeps the parts that are done. The checks come first: if one fails, no joined code is scored.
set -uo pipefail
cd "$(dirname "$0")/../../.." || exit 0
export D=out/burden_feasibility_20261102
export A=$D/adni O=$D/adni/stage376 H=$D/stage376
export T=$(mktemp -d)  # the pod's own temporary folder; it goes with the pod
stop() { echo "$(date '+%F %T') JOB FAILED: $*"; exit 0; }
check() { # FILE SHA
    [ "$(sha256sum "$1" 2> /dev/null | cut -c1-12)" = "$2" ] || stop "$1 is not the checked $2"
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
check $D/stage376/refit376.py 0d3d1d984e91
check $D/stage376/codes376.json 222ceebf4c4a
check $D/stage376/rules_frozen.md 76b087bf3e23
check $D/stage376/amendment_frozen.md 5842b56cd694
check $D/stage376/groups376.json a49588206a37
saved=$(for h in T1 FLAIR side; do for i in $(seq 0 17); do echo "$A/stage371/parts/bias_F16_${h}_$i.npz"; done; done)
[ "$(cat $saved 2> /dev/null | sha256sum | cut -c1-12)" = "fa43eff79481" ] || stop "stage 371's saved parts are not the checked ones"
export PYTHONPATH=$H:$D/stage371:$D/stage344:$D/stage339:$D/stage328:$D/stage331:$D/stage323:$D/stage318:$D/stage305:$D/stage304/quick:$D/stage281:$D/stage260:$D/stage251:$D/stage187:$D/stage208:$D/stage90:$D:out/regional_pilot_20261028/shim:.:$A/stage115/vendor
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 THREADS=2 PYTHONWARNINGS=ignore PYTHONDONTWRITEBYTECODE=1
export MALLOC_MMAP_MAX_=0 MALLOC_TRIM_THRESHOLD_=100000000000  # keeps freed memory for the next batch; speed only
echo "$(date '+%F %T') START stage 376 on $(hostname); rules sha256 $(sha256sum "$H/rules_frozen.md" | cut -c1-64); change to checks 3 and 4 $(sha256sum "$H/amendment_frozen.md" | cut -c1-64)"
python - <<'END' || stop "a module comes from another place"
import importlib

for m, d in {'score376': 'stage376', 'all371': 'stage371', 'fair344': 'stage344', 'one339': 'stage339', 'pairs328': 'stage328', 'ways323': 'stage323', 'score305': 'stage305', 'bias304': 'quick', 'both304': 'quick', 'core281': 'stage281', 'code_to_code': 'stage187'}.items():
    f = importlib.import_module(m).__file__
    assert f.split("/")[-2] == d, (m, f)
END
python "$H/score376.py" files --adni "$A" || stop "check 1"
mkdir -p "$O/logs" "$O/parts" "$O/fits" "$O/made"
FLAGS="--adni $A --bank2 $A/bank_n4_96 --anchors $A/stage105/anchors.csv --freesurfer $A/stage138/freesurfer.csv --manifest $A/bank_n4_64/manifest.csv --demographics $A/stage112b/demographics.csv --apoe $A/stage112b/apoe.csv --plasma $A/stage115/upenn_plasma.csv --mmse $A/stage115/mmse.csv --tables146 $A/stage146/tables --tables173 $A/stage173/tables --ashs $A/stage208/tables/ADNI_PICSLASHS_14Dec2026.csv"
export FLAGS
keep() { # FOLDER NAME SCRIPT COMMAND...: written whole or not at all; kept if it is there
    local to=$1 f=$2 script=$3 cmd=$4; shift 4
    [ -s "$O/$to/$f.npz" ] && return 0
    python "$H/$script" "$cmd" "$T/$f.npz" "$@" $FLAGS > "$O/logs/$f.log" 2>&1 && cp "$T/$f.npz" "$O/$to/.$f.$(hostname)" && mv "$O/$to/.$f.$(hostname)" "$O/$to/$f.npz"
}
one() { # CODE HOW CHUNK, or fit CODE RUN HOW, or made SECOND RUN
    if [ "$1" = made ]; then keep made "made_$2_$3" score376.py madeup --second "$2" --run "$3"; elif [ "$1" = fit ]; then keep fits "fit_$2_$3_$4" refit376.py fit --kind "$2" --run "$3" --how "$4"; else keep parts "bias_$1_$2_$3" score376.py score --kind "$1" --how "$2" --chunk "$3"; fi
}
export -f keep one
run() { xargs -P 14 -L 1 bash -c 'one "$@"' _ || stop "a part failed: $(tail -q -n 1 "$O"/logs/{bias,fit,made}_*.log 2> /dev/null | grep -v '^PART\|^FIT\|^MADE' | head -n 2 | cut -c1-160 | tr '\n' ' ')"; }
run < <(for k in nothing copy signal noise; do for s in 0 1 2; do echo "made $k $s"; done; done)
python "$H/score376.py" madejoin "$O/madeup.json" --dir "$O/made" || stop "check 3, the made-up data"
[ "$(python "$H/score376.py" list first | wc -l) $(python "$H/score376.py" list rest | wc -l)" = "324 324" ] || stop "the list of parts"
run < <(python "$H/score376.py" list first)
python "$H/score376.py" checks "$O/checks.json" --parts "$O/parts" --adni "$A" --madeup "$O/madeup.json" || stop "a check fails; no joined code was scored"
echo "$(date '+%F %T') CHECKS 1 TO 4 PASS; the joined codes start"
python "$H/score376.py" list rest > "$T/rest"
run < <(head -n 108 "$T/rest"; for k in FF FS; do for r in 0 1 2; do for h in T1 FLAIR side; do echo "fit $k $r $h"; done; done; done; tail -n +109 "$T/rest")
echo "$(date '+%F %T') every part is done"
python "$H/score376.py" join "$O/result.json" --parts "$O/parts" --checks "$O/checks.json" > "$O/logs/join.log" 2>&1 || stop "join: $(tail -n 1 "$O/logs/join.log" | cut -c1-200)"
python "$H/refit376.py" compare "$O/again.json" --fits "$O/fits" --parts "$O/parts" --result "$O/result.json" > "$O/logs/again.log" 2>&1
[ -s "$O/again.json" ] || stop "the recount: $(tail -n 1 "$O/logs/again.log" | cut -c1-200)"
n=$(cat "$O"/*.json "$O"/logs/*.log | grep -a -c -E '[0-9]{3}_S_[0-9]{3,5}' || true)
[ "$n" = 0 ] || stop "the outputs hold a subject ID ($n lines)"
python "$H/score376.py" rule "$O/result.json" --checks "$O/checks.json" --again "$O/again.json" --out "$O/rule.txt" || stop "a check fails; no comparison was read"
echo "$(date '+%F %T') JOB DONE scoring"
