#!/bin/bash
# Stage 354 (rules: causal/stage354/NOTES.md): how much of the run-to-run agreement comes from what only one scan type shows? One CPU job, nothing trained. Writes adni/stage354/: group results
# only; it refuses to finish if an output holds a subject ID. Always exits 0, because a non-zero exit makes Run:ai start the pod again; the last line says how it ended.
# A pod that is started again keeps the parts that are done.      bash out/burden_feasibility_20261102/stage354/job_s354.sh
set -uo pipefail
cd "$(dirname "$0")/../../.." || exit 0
export D=out/burden_feasibility_20261102
export A=$D/adni O=$D/adni/stage354
export T=$(mktemp -d)
trap 'rm -rf "$T"' EXIT
say() { echo "$(date '+%F %T') $*"; }
stop() { say "SPLIT FAILED: $*"; exit 0; }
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
check $D/stage90/chart_check.py 978d7496f9c3
check $D/stage90/panel_check.py 92e7c6423f08
check $D/stage90/pool_check.py 2f8b736fe7ea
check $D/warm.py 69506dc92387
check eval/causal/latent_causal_discovery.py f32003e50618
check eval/causal/run_causal_recovery.py 5bfb00983f16
check eval/causal/tabular_discovery.py 0b0a034587e9
check eval/causal/tabular_scm.py 47f552f1880c
check $D/stage222/seed_stability.py daf32adad324
check $D/stage348/stable348.py fb6f7006bf67
check $D/stage187/nuisance.py a40e0127a372
check $D/adni/stage348/result.json b085c3f13882
check $D/stage354/split354.py 197145c2d332
check $D/stage354/recount354.py 8d775a438875
export PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH=$D/stage354:$D/stage348:$D/stage222:$D/stage339:$D/stage328:$D/stage331:$D/stage323:$D/stage318:$D/stage305:$D/stage304/quick:$D/stage281:$D/stage260:$D/stage251:$D/stage187:$D/stage208:$D/stage90:$D:out/regional_pilot_20261028/shim:.:$A/stage115/vendor
threads() { export OMP_NUM_THREADS=$1 OPENBLAS_NUM_THREADS=$1 MKL_NUM_THREADS=$1 THREADS=$1; }
say "stage 354 on $(hostname), $(nproc) CPUs"
threads 1
python - <<'END' || stop "a module comes from another place"
import importlib

for m, d in {'split354': 'stage354', 'stable348': 'stage348', 'seed_stability': 'stage222', 'bias304': 'quick', 'both304': 'quick', 'core281': 'stage281', 'code_to_code': 'stage187', 'adni_audit': 'stage187', 'nuisance': 'stage187'}.items():
    f = importlib.import_module(m).__file__
    assert f.split("/")[-2] == d, (m, f)
END
mkdir -p "$O/logs" "$O/parts"
S=$D/stage354/split354.py
python "$S" files --adni "$A" || stop "a code file is not the named one"
python "$S" design "$T/design.npz" --adni "$A" --manifest "$A/bank_n4_64/manifest.csv" --anchors "$A/stage105/anchors.csv" --bank2 "$A/bank_n4_96" --jobs 14 || stop "the acquisition settings"
threads 2
one() { # TEST KIND VARIANT|-: written whole or not at all; kept if it is there
    if [ "$1" = split ]; then f=split_$2_$3; else f=read_$2; fi
    [ -s "$O/parts/$f.npz" ] && return 0
    if [ "$1" = split ]; then set -- split "$T/$f.npz" --kind "$2" --variant "$3" --adni "$A" --design "$T/design.npz"
    else set -- read "$T/$f.npz" --kind "$2" --adni "$A" --measures "$D/stage304/quick/measures.json" --bank2 "$A/bank_n4_96" --anchors "$A/stage105/anchors.csv" \
        --freesurfer "$A/stage138/freesurfer.csv" --manifest "$A/bank_n4_64/manifest.csv" --demographics "$A/stage112b/demographics.csv" --apoe "$A/stage112b/apoe.csv" \
        --plasma "$A/stage115/upenn_plasma.csv" --mmse "$A/stage115/mmse.csv" --tables146 "$A/stage146/tables" --tables173 "$A/stage173/tables" --ashs "$A/stage208/tables/ADNI_PICSLASHS_14Dec2026.csv"; fi
    python "$D/stage354/split354.py" "$@" > "$O/logs/$f.log" 2>&1 && cp "$T/$f.npz" "$O/parts/.$f.$(hostname)" && mv "$O/parts/.$f.$(hostname)" "$O/parts/$f.npz"
}
export -f one
[ "$(python "$S" list | wc -l)" = 28 ] || stop "the list of parts"
python "$S" list | xargs -P 12 -L 1 bash -c 'one "$@"' _ || stop "a part failed: $(tail -q -n 1 "$O"/logs/split_*.log "$O"/logs/read_*.log | grep -v '^PART' | head -n 2 | cut -c1-200 | tr '\n' ' ')"
say "the parts are done"
threads 4
python "$S" join "$O/result.json" --parts "$O/parts" > "$O/logs/join.log" 2>&1 || stop "join: $(tail -n 1 "$O/logs/join.log" | cut -c1-200)"
n=$(cat "$O/result.json" "$O"/logs/*.log | grep -a -c -E '[0-9]{3}_S_[0-9]{3,5}' || true)
[ "$n" = 0 ] || stop "the outputs hold a subject ID ($n lines)"
python "$S" rule "$O/result.json" --before "$A/stage348/result.json" --out "$O/rule.txt" > /dev/null || stop "rule"
python "$D/stage354/recount354.py" "$O/result.json" --parts "$O/parts" 2>&1 | tee "$O/logs/recount.log"
grep -q '^RECOUNT AGREES' "$O/logs/recount.log" || stop "the recount disagrees"
say "SPLIT DONE"
