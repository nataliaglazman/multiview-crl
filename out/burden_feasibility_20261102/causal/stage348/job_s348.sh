#!/bin/bash
# Stage 348 (rules: causal/stage348/NOTES.md): do two training runs of the same model learn the same code? One CPU job, nothing trained. Writes adni/stage348/: group results
# only; it refuses to finish if an output holds a subject ID. Always exits 0, because a non-zero exit makes Run:ai start the pod again; the last line says how it ended.
# A pod that is started again keeps the parts that are done.      bash out/burden_feasibility_20261102/stage348/job_s348.sh
set -uo pipefail
cd "$(dirname "$0")/../../.." || exit 0
export D=out/burden_feasibility_20261102
export A=$D/adni O=$D/adni/stage348
export T=$(mktemp -d)
trap 'rm -rf "$T"' EXIT
say() { echo "$(date '+%F %T') $*"; }
stop() { say "STABILITY FAILED: $*"; exit 0; }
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
check $D/stage338/untrained338.py 24780f61f2c6
check $D/stage276/warm.py 7722db0a2a5e
check $D/stage276/export276.py 1e1537ea7743
check $D/stage90/adni_width.py 04369a9e05ec
check $D/stage348/stable348.py fb6f7006bf67
check $D/stage348/recount348.py cff2b7245457
list() { for k in $1; do for h in T1 FLAIR side; do for i in 0 1 2 3 4 5; do echo "$A/$2/parts/bias_${k}_${h}_${i}of6.npz"; done; done; for h in T1 FLAIR both; do echo "$A/$3/parts/graph_${k}_${h}_0of1.npz"; done; done; }
[ "$(cat $(list "Se Qe R1e P1e S Qt" stage344 stage344) 2> /dev/null | sha256sum | cut -c1-12)" = e5b95b868773 ] || stop "stage 344's saved parts are not the checked ones"
[ "$(cat $(list "R1 P1t" stage328 stage339) 2> /dev/null | sha256sum | cut -c1-12)" = 997fcb2ca3f8 ] || stop "the saved parts of stages 328 and 339 are not the checked ones"
SHIM=out/regional_pilot_20261028/shim:.
export PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore PYTHONDONTWRITEBYTECODE=1
SCORE=$D/stage348:$D/stage222:$D/stage339:$D/stage328:$D/stage331:$D/stage323:$D/stage318:$D/stage305:$D/stage304/quick:$D/stage281:$D/stage260:$D/stage251:$D/stage187:$D/stage208:$D/stage90:$D:$SHIM:$A/stage115/vendor
threads() { export OMP_NUM_THREADS=$1 OPENBLAS_NUM_THREADS=$1 MKL_NUM_THREADS=$1 THREADS=$1; }
say "stage 348 on $(hostname), $(nproc) CPUs"
threads 2
export PYTHONPATH=$SCORE
python - <<'END' || stop "a module comes from another place"
import importlib

for m, d in {'stable348': 'stage348', 'seed_stability': 'stage222', 'graph331': 'stage331', 'pc331': 'stage331', 'bias304': 'quick', 'both304': 'quick', 'core281': 'stage281', 'code_to_code': 'stage187', 'adni_anchors': 'stage187', 'score260': 'stage260'}.items():
    f = importlib.import_module(m).__file__
    assert f.split("/")[-2] == d, (m, f)
END
mkdir -p "$O/logs" "$O/parts" "$O/exports" "$O/ckpt"
one() { # TEST CODE WHICH: written whole or not at all; kept if it is there
    f=$1_$2_$3
    [ -s "$O/parts/$f.npz" ] && return 0
    if [ "$1" = agree ]; then set -- agree "$T/$f.npz" --kind "$2" --run "$3" --adni "$A"
    else set -- read "$T/$f.npz" --kind "$2" --how "$3" --adni "$A" --measures "$D/stage304/quick/measures.json" --bank2 "$A/bank_n4_96" --anchors "$A/stage105/anchors.csv" \
        --freesurfer "$A/stage138/freesurfer.csv" --manifest "$A/bank_n4_64/manifest.csv" --demographics "$A/stage112b/demographics.csv" --apoe "$A/stage112b/apoe.csv" \
        --plasma "$A/stage115/upenn_plasma.csv" --mmse "$A/stage115/mmse.csv" --tables146 "$A/stage146/tables" --tables173 "$A/stage173/tables" --ashs "$A/stage208/tables/ADNI_PICSLASHS_14Dec2026.csv"; fi
    python "$D/stage348/stable348.py" "$@" > "$O/logs/$f.log" 2>&1 && cp "$T/$f.npz" "$O/parts/.$f.$(hostname)" && mv "$O/parts/.$f.$(hostname)" "$O/parts/$f.npz"
}
export -f one
parts() { python "$D/stage348/stable348.py" list "$1"; }
worst() { tail -q -n 1 "$O"/logs/agree_*.log "$O"/logs/read_*.log | grep -v '^PART' | head -n 2 | cut -c1-200 | tr '\n' ' '; }
python "$D/stage348/stable348.py" files main --adni "$A" || stop "a code file is not the named one"
[ "$(parts main | wc -l)" = 66 ] && [ "$(parts late | wc -l)" = 24 ] || stop "the list of parts"
parts main | xargs -P 12 -L 1 bash -c 'one "$@"' _ || stop "a part failed: $(worst)"
say "the main parts are done"

# This stage's own exports, on the CPU: 1 mm seeds 3 to 5 at step 20,000, the 2 mm network before training, and a check against a saved export. If one fails, the rows that need
# them are left out and named; the rest goes on.
E=codebatch_predict0_c512_20k
export_one() { # NAME RUN WEIGHTS|none SHA
    [ -s "$O/exports/$1.npz" ] && return 0
    mkdir -p "$O/ckpt/$1" "$T/exports_$1"
    cp "$A/runs/$2/report.json" "$O/ckpt/$1/report.json"
    if [ "$3" = none ]; then set -- "$1" "$D/stage338/untrained338.py"
    else
        [ "$(sha256sum "$A/runs/$2/$3" | cut -c1-12)" = "$4" ] || { echo "$1: other weights"; return 1; }
        ln -sfn "$PWD/$A/runs/$2/$3" "$O/ckpt/$1/model.pt"
        set -- "$1" "$D/stage276/export276.py"
    fi
    PYTHONPATH=$D/stage338:$D/stage276:$D/stage90:$D:out/regional_pilot_20261028/shim:. python "$2" "$T/exports_$1" "$O/ckpt/$1" > "$O/logs/export_$1.log" 2>&1 \
        && cp "$T/exports_$1/$1.npz" "$O/exports/.$1.$(hostname)" && mv "$O/exports/.$1.$(hostname)" "$O/exports/$1.npz" && echo "$(date '+%F %T') exported $1"
}
export -f export_one
late() {
    threads 8
    S2=adni_n4_96_${E}_j1p5_aeenc_scanonly_s42
    {
        echo "${S2}_step20000 $S2 model_20000.pt c27c11ac6f36"
        for s in 42 1 2; do echo "adni_n4_96_${E}_j1p5_aeenc_scanonly_s${s}_untrained adni_n4_96_${E}_j1p5_aeenc_scanonly_s$s none none"; done
        while read -r net s sha; do r=adni_n4_192_${E}_j3_${net}_scanonly_s$s; echo "${r}_step20000 $r model_20000.pt $sha"; done <<'END'
aeenc5 3 30b1513224a0
aeenc5 4 8b86eb2dae83
aeenc5 5 63f9d0adeb30
aerecon5 3 894bc7dc6f83
aerecon5 4 c67d63ee7dba
aerecon5 5 fe601a5ea22a
END
    } | xargs -P 2 -L 1 bash -c 'export_one "$@"' _ || return 1
    threads 2
    python "$D/stage348/stable348.py" same "$O/exports/${S2}_step20000.npz" "$A/stage333/exports/${S2}_step20000.npz" || return 1
    python "$D/stage348/stable348.py" files late --adni "$A" || return 1
    parts late | xargs -P 12 -L 1 bash -c 'one "$@"' _ || return 1
}
rm -f "$O/late_ok"
if late; then touch "$O/late_ok"; say "the late parts are done"; else say "LATE PARTS LEFT OUT: $(tail -q -n 1 "$O"/logs/export_*.log | cut -c1-160 | tail -n 3 | tr '\n' ' ') $(worst)"; fi
threads 4
python "$D/stage348/stable348.py" join "$O/result.json" --parts "$O/parts" --measures "$D/stage304/quick/measures.json" --adni "$A" > "$O/logs/join.log" 2>&1 || stop "join: $(tail -n 1 "$O/logs/join.log" | cut -c1-200)"
n=$(cat "$O/result.json" "$O"/logs/*.log | grep -a -c -E '[0-9]{3}_S_[0-9]{3,5}' || true)
[ "$n" = 0 ] || stop "the outputs hold a subject ID ($n lines)"
python "$D/stage348/stable348.py" rule "$O/result.json" --out "$O/rule.txt" > /dev/null || stop "rule"
python "$D/stage348/recount348.py" "$O/result.json" --parts "$O/parts" 2>&1 | tee "$O/logs/recount.log"
grep -q '^RECOUNT AGREES' "$O/logs/recount.log" || stop "the recount disagrees"
say "STABILITY DONE"
