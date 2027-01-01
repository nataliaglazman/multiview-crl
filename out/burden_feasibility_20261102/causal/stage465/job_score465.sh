#!/bin/bash
# Stage 465 (rules: causal/stage465/NOTES.md), the job without a graphics card: readings and bias. Nothing is trained; written by make_jobs465.py.
# Files with one row a person stay in adni/stage465 on the cluster. Always exits 0 (a non-zero exit makes Run:ai start the pod again); the last line says how it ended. A pod that is
# started again keeps the pieces that are done.
set -uo pipefail
cd "$(dirname "$0")/../../.." || exit 0
export D=out/burden_feasibility_20261102
export A=$D/adni O=$D/adni/stage465 H=$D/stage465
stop() { echo "$(date '+%F %T') JOB FAILED: $*"; exit 0; }
check() { # FILE SHA
    [ "$(sha256sum "$1" 2> /dev/null | cut -c1-12)" = "$2" ] || stop "$1 is not the checked $2"
}
clean() { # refuse an output that names a person
    local n; n=$(cat "$@" 2> /dev/null | grep -a -c -E '[0-9]{3}_S_[0-9]{3,5}|sub-[0-9A-Za-z]|ses-[0-9A-Za-z]|EPAD[0-9]{3}' || true)
    [ "$n" = 0 ] || stop "the outputs hold a subject ID ($n lines)"
}
check $D/stage400/read400.py 3bec8d4ddf11
check $D/stage384/read384.py 1a04d9eb9c43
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
check $D/stage375/score375.py 1774bc6d70c7
check $D/stage317/plain317.py 86b931499eba
check $D/stage330/maps330.npz 2b634e72aabc
check $D/stage406/read406.py 6a46f8b67c24
check $D/stage425/score425.py 1cdb1905d806
check $D/stage425/measures425.json 2333aba7e5b4
check $D/stage431c/score431.py 729c3d87dc1c
check $D/stage460/score460.py 41ff880445d4
check $D/stage460/nets460.py d5268f9e6771
check $A/stage425/people.npz c1e0e29cc150
check $A/stage460/codes/t42.npz 10494e01e1b3
check $A/stage460/codes/u42.npz 43ffc7c323a8
check $A/stage460/codes/p42.npz 2966662ef139
check $A/stage460/codes/q42.npz 1bf5d65e9503
check $A/stage460/parts/t42.npz 702eb1c536c7
check $A/stage460/bias/t42.npz 603826b4eb2e
check $A/stage460/parts/u42.npz 8102a9c81402
check $A/stage460/bias/u42.npz 2490c0a29123
check $A/stage431/layers/c42.npz 7b56ad228e45
check $A/stage431/parts/p8_c42.npz c5ccc9bed39a
check $A/stage431/layers/a42.npz 654dc4b013ee
check $A/stage431/parts/p8_a42.npz 52b00aa4ef64
check $A/stage431/layers/u42.npz 7929018c93f6
check $A/stage431/parts/p8_u42.npz 062bfcb1e0d4
check $A/stage460/codes/t1.npz 2a67bad780a7
check $A/stage460/codes/u1.npz c4c6264bf880
check $A/stage460/codes/p1.npz 86f9a59f167b
check $A/stage460/codes/q1.npz 5aeb06c186f9
check $A/stage460/parts/t1.npz 7560fe01c5a9
check $A/stage460/bias/t1.npz c30a9610551e
check $A/stage460/parts/u1.npz fbb06df6ff70
check $A/stage460/bias/u1.npz 236a5b0b71bc
check $A/stage431/layers/c1.npz 1b640e0962e0
check $A/stage431/parts/p8_c1.npz 373f6f3a7cd2
check $A/stage431/layers/a1.npz 2eb4eb6df9c6
check $A/stage431/parts/p8_a1.npz 129feae886e5
check $A/stage431/layers/u1.npz 5923081e4f63
check $A/stage431/parts/p8_u1.npz 4d45f8be6cdb
check $A/stage460/codes/t2.npz 40cbba0d372d
check $A/stage460/codes/u2.npz 619f9db4e876
check $A/stage460/codes/p2.npz f62bdde6d13e
check $A/stage460/codes/q2.npz 6321aa3ecde2
check $A/stage460/parts/t2.npz 53b411a5c35b
check $A/stage460/bias/t2.npz bec4da1ee27f
check $A/stage460/parts/u2.npz f217d188fa2e
check $A/stage460/bias/u2.npz dc86b303c3b4
check $A/stage431/layers/c2.npz de00c16b0edf
check $A/stage431/parts/p8_c2.npz 29baf8406b7f
check $A/stage431/layers/a2.npz 074c4ccbff87
check $A/stage431/parts/p8_a2.npz ac83d3e866f3
check $A/stage431/layers/u2.npz a944bc8fa857
check $A/stage431/parts/p8_u2.npz df5c80571696
check $H/NOTES.md 5cbf39c6c9c5
check $H/netlist.py ab281913a36e
check $H/score465.py 6d803d6a4534
check $H/recount465.py 4b3bd817acc4
mkdir -p "$O/logs" || stop "no folder"
export PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore PYTHONDONTWRITEBYTECODE=1
export MALLOC_MMAP_MAX_=0 MALLOC_TRIM_THRESHOLD_=100000000000  # keeps freed memory for the next piece; speed only
echo "$(date '+%F %T') START stage 465 scoring on $(hostname); rules sha256 $(sha256sum "$H/NOTES.md" | cut -c1-64)"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
export PYTHONPATH=$H:$D/stage460:$D/stage431c:$D/stage425:$D/stage406:$D/stage400:$D/stage384:$D/stage376:$D/stage371:$D/stage375:$D/stage344:$D/stage339:$D/stage328:$D/stage331:$D/stage323:$D/stage318:$D/stage317:$D/stage305:$D/stage304/quick:$D/stage281:$D/stage260:$D/stage251:$D/stage187:$D/stage208:$D/stage90:$D:out/regional_pilot_20261028/shim:.:$A/stage115/vendor
python - <<'END' || stop "a module comes from another place"
import importlib

for m, d in {'score465': 'stage465', 'netlist': 'stage465', 'score460': 'stage460', 'nets460': 'stage460', 'score431': 'stage431c', 'score425': 'stage425', 'read406': 'stage406', 'read400': 'stage400', 'read384': 'stage384', 'score376': 'stage376', 'all371': 'stage371', 'score375': 'stage375', 'plain317': 'stage317', 'fair344': 'stage344', 'one339': 'stage339', 'pairs328': 'stage328', 'ways323': 'stage323', 'score305': 'stage305', 'bias304': 'quick', 'both304': 'quick', 'core281': 'stage281', 'score281': 'stage281', 'code_to_code': 'stage187', 'swap_tests': 'stage187', 'panel_check': 'stage90', 'score260': 'stage260'}.items():
    f = importlib.import_module(m).__file__
    assert f.split("/")[-2] == d, (m, f)
END
[ -z "${S425_STUDIES:-}" ] || stop "a setting of the tests is on"
grep -q '"E5 finite": true' "$O/report.json" 2> /dev/null || stop "the export has not ended well"
step() { # COMMAND ARGS...
    python "$H/score465.py" "$1" "$O" --adni "$A" "${@:2}" > "$O/logs/$1.log" 2>&1 || { clean "$O/logs/$1.log"; stop "$1: $(tail -n 1 "$O/logs/$1.log" | cut -c1-250)"; }
    clean "$O/logs/$1.log"; echo "$(date '+%F %T') $1: $(tail -n 1 "$O/logs/$1.log" | cut -c1-300)"
}
agrees() { # NAME: how the second program ended
    clean "$O/logs/$1.log"
    tail -n 1 "$O/logs/$1.log" | grep -qx "RECOUNT AGREES" && echo "$(date '+%F %T') $1: the second program agrees" || { echo "$(date '+%F %T') $1: THE SECOND PROGRAM: $(tail -n 1 "$O/logs/$1.log" | cut -c1-200)"; bad="$bad $1"; }
}
bad=""
step read --jobs 12
step result
clean "$O"/{known,way,result}.json "$O/rule.txt" "$O/measures.csv"
echo "$(date '+%F %T') bias and the second program side by side"
python "$H/recount465.py" "$O" "$A" readings 6 > "$O/logs/recount.log" 2>&1 & other=$!
step bias --jobs 8
step biasresult
clean "$O"/bias.{json,txt}
wait $other
agrees recount
python "$H/recount465.py" "$O" "$A" bias > "$O/logs/recount_bias.log" 2>&1
agrees recount_bias
[ -z "$bad" ] || stop "everything ran; the second program does not agree:$bad"
echo "$(date '+%F %T') JOB DONE scoring, the second program agrees"
