#!/bin/bash
# Stage 380 (rules: causal/stage380/NOTES.md): bias left after adjusting for the other FreeSurfer measures, with and without our code, from saved codes. ONE CPU job, nothing trained; written by
# make_job380.py. Writes adni/stage380/: group results only; it refuses to finish if an output holds a subject ID. Always exits 0 (a non-zero exit makes Run:ai start the pod again); the last
# line says how it ended. A pod that is started again keeps the parts that are done. No comparison is computed unless every check passes.
set -uo pipefail
cd "$(dirname "$0")/../../.." || exit 0
export D=out/burden_feasibility_20261102
export A=$D/adni O=$D/adni/stage380 H=$D/stage380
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
check $D/stage380/rest380.py fb17b605d16b
check $D/stage380/refit380.py 969cd26d911f
check $D/stage380/lists380.json fcdef2acc100
check $D/stage380/rules_frozen.md 878704727fbf
saved() { # SHA FILES: the saved parts of earlier stages, read in this order
    local sha=$1; shift
    [ "$(cat "$@" 2> /dev/null | sha256sum | cut -c1-12)" = "$sha" ] || stop "the saved parts are not the checked ones: $1"
}
for k in F16:fa43eff79481 Se:bfa9bd8822eb; do saved "${k#*:}" $(for h in T1 FLAIR side; do for i in $(seq 0 17); do echo "$A/stage371/parts/bias_${k%:*}_${h}_$i.npz"; done; done); done
for k in stage323b/parts/best_both:e4a79952e6be stage323c/parts/best_T1:8d6004ed47ad stage323c/parts/best_FLAIR:aa0270d1d9cc; do saved "${k#*:}" $(for i in 0 1 2 3 4 5; do echo "$A/${k%:*}_W_${i}of6.npz"; done); done
export PYTHONPATH=$H:$D/stage371:$D/stage344:$D/stage339:$D/stage328:$D/stage331:$D/stage323:$D/stage318:$D/stage305:$D/stage304/quick:$D/stage281:$D/stage260:$D/stage251:$D/stage187:$D/stage208:$D/stage90:$D:out/regional_pilot_20261028/shim:.:$A/stage115/vendor
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 THREADS=2 PYTHONWARNINGS=ignore PYTHONDONTWRITEBYTECODE=1
export MALLOC_MMAP_MAX_=0 MALLOC_TRIM_THRESHOLD_=100000000000  # keeps freed memory for the next batch; speed only
echo "$(date '+%F %T') START stage 380 on $(hostname); rules sha256 $(sha256sum "$H/rules_frozen.md" | cut -c1-64)"
python - <<'END' || stop "a module comes from another place"
import importlib

for m, d in {'rest380': 'stage380', 'all371': 'stage371', 'fair344': 'stage344', 'one339': 'stage339', 'pairs328': 'stage328', 'ways323': 'stage323', 'codes323': 'stage323', 'bias304': 'quick', 'both304': 'quick', 'core281': 'stage281', 'score260': 'stage260', 'panel_check': 'stage90', 'code_to_code': 'stage187', 'adni_anchors': 'stage187'}.items():
    f = importlib.import_module(m).__file__
    assert f.split("/")[-2] == d, (m, f)
END
python "$H/rest380.py" files --adni "$A" || stop "check 1"
mkdir -p "$O/logs" "$O/parts" "$O/fits"
FLAGS="--adni $A --bank2 $A/bank_n4_96 --anchors $A/stage105/anchors.csv --freesurfer $A/stage138/freesurfer.csv --manifest $A/bank_n4_64/manifest.csv --demographics $A/stage112b/demographics.csv --apoe $A/stage112b/apoe.csv --plasma $A/stage115/upenn_plasma.csv --mmse $A/stage115/mmse.csv --tables146 $A/stage146/tables --tables173 $A/stage173/tables --ashs $A/stage208/tables/ADNI_PICSLASHS_14Dec2026.csv"
export FLAGS
keep() { # FOLDER NAME SCRIPT COMMAND...: written whole or not at all; kept if it is there
    local to=$1 f=$2 script=$3 cmd=$4; shift 4
    [ -s "$O/$to/$f.npz" ] && return 0
    python "$H/$script" "$cmd" "$T/$f.npz" "$@" $FLAGS > "$O/logs/$f.log" 2>&1 && cp "$T/$f.npz" "$O/$to/.$f.$(hostname)" && mv "$O/$to/.$f.$(hostname)" "$O/$to/$f.npz" && rm "$T/$f.npz"
}
one() { # KIND HOW CHUNK, or fit WAY CHUNK
    if [ "$1" = fit ]; then keep fits "fit_$3_$2" refit380.py fit --chunk "$3" --way "$2"; else keep parts "$1_$2_$3" rest380.py score --kind "$1" --how "$2" --chunk "$3"; fi
}
export -f keep one
run() { xargs -P 14 -L 1 bash -c 'one "$@"' _ || stop "a part failed: $(tail -q -n 1 "$O"/logs/*_*_*.log 2> /dev/null | grep -v '^PART\|^FIT' | head -n 2 | cut -c1-160 | tr '\n' ' ')"; }
[ "$(python "$H/rest380.py" list first | wc -l) $(python "$H/rest380.py" list rest | wc -l)" = "160 315" ] || stop "the list of parts"
run < <(python "$H/rest380.py" list first)
python "$H/rest380.py" checks "$O/checks_first.json" --parts "$O/parts" --adni "$A" --which first || stop "a check fails; no list was scored together with a code"
echo "$(date '+%F %T') CHECKS 1 TO 6 PASS; the lists with a code start"
run < <(for w in A B; do for i in $(seq 0 34); do echo "fit $w $i"; done; done; python "$H/rest380.py" list rest)
echo "$(date '+%F %T') every part is done"
python "$H/rest380.py" checks "$O/checks.json" --parts "$O/parts" --adni "$A" --which all || stop "a check fails; no comparison was computed"
python "$H/rest380.py" join "$O/result.json" --parts "$O/parts" --adni "$A" --checks "$O/checks.json" > "$O/logs/join.log" 2>&1 || stop "join: $(tail -n 1 "$O/logs/join.log" | cut -c1-200)"
python "$H/refit380.py" compare "$O/again.json" --fits "$O/fits" --parts "$O/parts" --saved "$A/stage371/parts" --result "$O/result.json" > "$O/logs/again.log" 2>&1
[ -s "$O/again.json" ] || stop "the second program: $(tail -n 1 "$O/logs/again.log" | cut -c1-200)"
n=$(cat "$O"/*.json "$O"/logs/*.log | grep -a -c -E '[0-9]{3}_S_[0-9]{3,5}' || true)
[ "$n" = 0 ] || stop "the outputs hold a subject ID ($n lines)"
python "$H/rest380.py" rule "$O/result.json" --checks "$O/checks.json" --again "$O/again.json" --out "$O/rule.txt" || stop "a check fails; no comparison was read"
echo "$(date '+%F %T') JOB DONE scoring"
