#!/bin/bash
# Stage 418 (rules: RULES_I.md): attempt G1, the answer. One processor job, nothing trained.   bash out/burden_feasibility_20261102/stage418m/job_score418i.sh
# Files with one row a person stay in adni/stage418m on the cluster. Always exits 0; the last line says how it ended. A pod that is started again keeps the pieces that are done.
set -uo pipefail
cd "$(dirname "$0")/../../.." || exit 0
export D=out/burden_feasibility_20261102
export A=$D/adni O=$D/adni/stage418m H=$D/stage418m
stop() { echo "$(date '+%F %T') JOB FAILED: $*"; exit 0; }
check() { # FILE SHA
    [ "$(sha256sum "$1" 2> /dev/null | cut -c1-12)" = "$2" ] || stop "$1 is not the checked $2"
}
clean() { # refuse an output that names a person
    local n; n=$(cat "$@" 2> /dev/null | grep -a -c -E '[0-9]{3}_S_[0-9]{3,5}' || true)
    [ "$n" = 0 ] || stop "the outputs hold a subject ID ($n lines)"
}
(cd "$H" && sha256sum -c --quiet frozen_m.sha256) || stop "a frozen file of stage 418m changed"
(cd "$D/stage418i" && sha256sum -c --quiet frozen_i.sha256) || stop "a frozen file of the networks changed"
check $D/stage406/read406.py 6a46f8b67c24
check $A/stage384/bias/Rc_0_side.npz 5799bac7c978
check $D/stage400/read400.py 3bec8d4ddf11
check $D/stage384/read384.py 1a04d9eb9c43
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
check $D/stage375/score375.py 1774bc6d70c7
check $D/stage317/plain317.py 86b931499eba
check $D/stage330/maps330.npz 2b634e72aabc
check $A/stage212/parcels212.npz 9d7f0db99139
check $A/stage384/ids.npy 4536ed32a42e
check $A/stage384/local/people.npz ed14c1d7d228
check $D/stage409b/layers409.py bcf613529532
check $D/stage410/adni410.py a8dcfb972442
check $D/stage410/core410.py 3cd2e023d79a
check $D/stage410/measures371.json fc3a1a5683bf
check $D/stage355/spots355.py c69f6529f12f
check $D/stage340/spot340.py 3c23bb5a72d7
check $A/bank_n4_96/val_t1.npy fab3b2e8f9b2
check $A/bank_n4_96/test_t1.npy 423c77ce9812
check $A/bank_n4_96/val_flair.npy 0e9cd197f2ba
check $A/bank_n4_96/test_flair.npy d46139e260c5
check $A/bank_n4_96/train_ids.npy 75fa26fdff79
check $A/bank_n4_96/val_ids.npy 2c84afdfa704
check $A/bank_n4_96/test_ids.npy 110f6930ec07
check $A/stage415/exports/adni_n4_96_codebatch_predict0_small256w4_c512_20k_j1p5_aeenc_scanonly_s1_step20000.npz 4e1440a65ce2
check $A/stage415/exports/adni_n4_96_codebatch_predict0_small256w4_c512_20k_j1p5_aeenc_scanonly_s2_step20000.npz 68434f85f7c0
check $A/stage415/exports/adni_n4_96_codebatch_predict0_small256w4_c512_20k_j1p5_aeenc_scanonly_s42_step20000.npz bf05f410c945
check $A/stage333/exports/adni_n4_96_codebatch_predict0_c512_20k_j1p5_aeenc_scanonly_s1_step20000.npz f0a165c58f89
check $A/stage333/exports/adni_n4_96_codebatch_predict0_c512_20k_j1p5_aeenc_scanonly_s2_step20000.npz e36dc258eb2e
check $A/stage333/exports/adni_n4_96_codebatch_predict0_c512_20k_j1p5_aeenc_scanonly_s42_step20000.npz 8f8d0ba8fc6c
check $A/stage344/exports/adni_n4_96_codebatch_predict0_c512_20k_j1p5_aerecon_scanonly_s1_step20000.npz 3fd67c278a25
check $A/stage344/exports/adni_n4_96_codebatch_predict0_c512_20k_j1p5_aerecon_scanonly_s2_step20000.npz 09a1c980dd15
check $A/stage344/exports/adni_n4_96_codebatch_predict0_c512_20k_j1p5_aerecon_scanonly_s42_step20000.npz 803cb3936fd1
timeout 1200 bash -c 'cd "$A/stage355" && sha256sum -c --quiet ../../stage364/banks.sha256' > /dev/null 2>&1 || stop "the scans with spots are not stage 364's"
mkdir -p "$O/logs" || stop "no folder"
export CUDA_VISIBLE_DEVICES= PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore PYTHONDONTWRITEBYTECODE=1 MALLOC_MMAP_MAX_=0 MALLOC_TRIM_THRESHOLD_=100000000000
export PYTHONPATH=$H:$D/stage409b:$D/stage406:$D/stage400:$D/stage384:$D/stage376:$D/stage371:$D/stage375:$D/stage344:$D/stage339:$D/stage328:$D/stage331:$D/stage323:$D/stage318:$D/stage317:$D/stage305:$D/stage304/quick:$D/stage281:$D/stage260:$D/stage251:$D/stage187:$D/stage208:$D/stage90:$D/stage355:$D/stage345:$D/stage343:$D/stage340:$D/stage330:$D/stage410:$D:out/regional_pilot_20261028/shim:.:$A/stage115/vendor
echo "$(date '+%F %T') START stage 418, attempt G1, the answer, on $(hostname); rules sha256 $(sha256sum "$H/RULES_I.md" | cut -c1-12)"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
python - <<'END' || stop "a module comes from another place"
import importlib

for m, d in {'score418i': 'stage418m', 'levels_real418': 'stage418m', 'levels418': 'stage418m', 'one418': 'stage418m', 'layers409': 'stage409b', 'look418': 'stage418m', 'predict418': 'stage418m', 'adni410': 'stage410', 'spots355': 'stage355', 'read406': 'stage406', 'read400': 'stage400', 'read384': 'stage384', 'score376': 'stage376', 'all371': 'stage371', 'score375': 'stage375', 'plain317': 'stage317', 'fair344': 'stage344', 'one339': 'stage339', 'pairs328': 'stage328', 'ways323': 'stage323', 'score305': 'stage305', 'bias304': 'quick', 'both304': 'quick', 'core281': 'stage281', 'score281': 'stage281', 'code_to_code': 'stage187', 'swap_tests': 'stage187', 'panel_check': 'stage90', 'score260': 'stage260'}.items():
    f = importlib.import_module(m).__file__
    assert f.split("/")[-2] == d, (m, f)
END
step() { # THREADS COMMAND ARGS...
    [ "$2" != result ] && [ -e "$O/logs/$2.done" ] && return
    OMP_NUM_THREADS=$1 OPENBLAS_NUM_THREADS=$1 MKL_NUM_THREADS=$1 python "$H/score418i.py" "$2" "$O" --adni "$A" --old "$A/stage418j" "${@:3}" > "$O/logs/$2.log" 2>&1 || stop "$2: $(tail -n 1 "$O/logs/$2.log" | cut -c1-250)"
    touch "$O/logs/$2.done"
    echo "$(date '+%F %T') $2: $(tail -n 1 "$O/logs/$2.log" | cut -c1-200)"
}
# stage 415's checkpoints at the three early steps, by its own export program; and the starts, on the scans that each network sees
EARLY=$D/stage228:$D/stage90:$D:out/regional_pilot_20261028/shim:.
[ "$(sha256sum "$A/stage418i/input/scans.sha256" "$A/stage418i/input_plain/scans.sha256" | wc -l)" = 2 ] || stop "the changed scans are missing"
mkdir -p "$A/stage418i/exports415"
for s in 42 1 2; do for at in 02000 04000 08000; do
    run=adni_n4_96_codebatch_predict0_small256w4_c512_20k_j1p5_aeenc_scanonly_s$s name=adni_n4_96_codebatch_predict0_small256w4_c512_20k_j1p5_aeenc_scanonly_s${s}_step$at
    [ -s "$A/stage418i/exports415/$name.npz" ] && continue
    mkdir -p "$O/ckpt/$name"; cp "$A/runs/$run/report.json" "$O/ckpt/$name/report.json"; ln -sfn "$(realpath "$A/runs/$run")/model_$at.pt" "$O/ckpt/$name/model.pt"
    PYTHONPATH=$EARLY OMP_NUM_THREADS=${S418_T:-12} MKL_NUM_THREADS=${S418_T:-12} OPENBLAS_NUM_THREADS=${S418_T:-12} python "$D/stage228/export228.py" "$O/exporting" "$O/ckpt/$name" > "$O/logs/export415.log" 2>&1 && mv "$O/exporting/$name.npz" "$A/stage418i/exports415/$name.npz" || stop "export of $name: $(tail -n 1 "$O/logs/export415.log" | cut -c1-200)"
done; done
echo "$(date '+%F %T') stage 415's early steps exported"
if [ ! -e "$O/logs/untrained.done" ]; then
    PYTHONPATH=$D/stage418i:$D/stage305:$D/stage90:$D:out/regional_pilot_20261028/shim:. OMP_NUM_THREADS=${S418_T:-12} MKL_NUM_THREADS=${S418_T:-12} OPENBLAS_NUM_THREADS=${S418_T:-12} python "$H/score418i.py" untrained "$O" --adni "$A" --edge ${S418_EDGE:-96} > "$O/logs/untrained.log" 2>&1 || stop "untrained: $(tail -n 1 "$O/logs/untrained.log" | cut -c1-250)"
    touch "$O/logs/untrained.done"; echo "$(date '+%F %T') untrained networks read out"
fi
step 12 sets
step 1 reads --jobs 16
step 1 bias --jobs 14
step 2 result
clean "$O"/result.json "$O/result.txt" "$O"/logs/*.log
echo "$(date '+%F %T') JOB DONE"
