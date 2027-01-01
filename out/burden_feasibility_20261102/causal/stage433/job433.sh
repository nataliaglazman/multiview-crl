#!/bin/bash
# Stage 433 (rules: RULES.md). Two processor jobs on saved codes, nothing is trained.   bash out/burden_feasibility_20261102/stage433/job433.sh graph|read
# graph: codes, people, the graph test, the marker as a node. read: waits for the people, then readings, links, the second program, and waits for the graphs before the result.
# Files with one row a person stay in adni/stage433. Always exits 0; the last line says how it ended. A pod that is started again keeps what is done.
set -uo pipefail
cd "$(dirname "$0")/../../.." || exit 0
WHAT=$1
export D=out/burden_feasibility_20261102
export A=$D/adni O=$D/adni/stage433 H=$D/stage433
mkdir -p "$O/logs"
stop() { echo "$(date '+%F %T') JOB FAILED ($WHAT): $*"; touch "$O/logs/$WHAT.failed"; exit 0; }
check() { # FILE SHA
    [ "$(sha256sum "$1" 2> /dev/null | cut -c1-12)" = "$2" ] || stop "$1 is not the checked $2"
}
rm -f "$O/logs/$WHAT.failed"
(cd "$H" && sha256sum -c --quiet frozen.sha256) || stop "a frozen file changed"
(cd "$D/stage418u" && sha256sum -c --quiet frozen_u.sha256) || stop "a file of stage 418 changed"
check $D/stage406/read406.py 6a46f8b67c24
check $A/stage384/bias/Rc_0_side.npz 5799bac7c978
check $D/stage400/read400.py 3bec8d4ddf11
check $D/stage384/read384.py 1a04d9eb9c43
check $D/stage384/recount384.py 248f994ec9a1
check $D/stage384/repair384.py 80f6d0e357e1
check $D/stage330/window330.py 4ae52d88c660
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
check $A/stage418p/exports/adni_n4_96_codebatch_predict0_aimlocal418_small256w0_c512_20k_j1p5_aeenc_scanonly_s42_step20000.npz f8c628f1c5e9
check $A/stage418p/exports/adni_n4_96_codebatch_predict0_aimlocal418_small256w0_c512_20k_j1p5_aeenc_scanonly_s1_step20000.npz 37534f1cee92
check $A/stage418p/exports/adni_n4_96_codebatch_predict0_aimlocal418_small256w0_c512_20k_j1p5_aeenc_scanonly_s2_step20000.npz 3b3016787b2d
check $A/stage418p/exports/adni_n4_96_codebatch_predict0_aimlocal418_small256w0_c512_20k_j1p5_aerecon_scanonly_s42_step20000.npz 1cec25156042
check $A/stage418p/exports/adni_n4_96_codebatch_predict0_aimlocal418_small256w0_c512_20k_j1p5_aerecon_scanonly_s1_step20000.npz f2863f0079d2
check $A/stage418p/exports/adni_n4_96_codebatch_predict0_aimlocal418_small256w0_c512_20k_j1p5_aerecon_scanonly_s2_step20000.npz 80ce84009981
check $A/stage420/exports/adni_n4_96_codebatch_predict0_own256w4_c512_20k_j1p5_aeenc_scanonly_s42_step20000.npz 68917113942e
check $A/stage420/exports/adni_n4_96_codebatch_predict0_own256w4_c512_20k_j1p5_aeenc_scanonly_s1_step20000.npz 87f0fb8bf02d
check $A/stage420/exports/adni_n4_96_codebatch_predict0_own256w4_c512_20k_j1p5_aeenc_scanonly_s2_step20000.npz 1af4fd1f3766
check $A/stage420/exports/adni_n4_96_codebatch_predict0_own256share_c512_20k_j1p5_aerecon_scanonly_s42_step20000.npz 019bbdb3e3d4
check $A/stage420/exports/adni_n4_96_codebatch_predict0_own256share_c512_20k_j1p5_aerecon_scanonly_s1_step20000.npz 59127576dec5
check $A/stage420/exports/adni_n4_96_codebatch_predict0_own256share_c512_20k_j1p5_aerecon_scanonly_s2_step20000.npz 8b55b1864066
check $A/stage421/exports/adni_n4_192_codebatch_predict0_small256w4_c512_20k_j3_aeenc5_scanonly_s42_step20000.npz 3857422598ff
check $A/stage421/exports/adni_n4_192_codebatch_predict0_small256w4_c512_20k_j3_aeenc5_scanonly_s1_step20000.npz ebeaf38d3ce8
check $A/stage421/exports/adni_n4_192_codebatch_predict0_small256w4_c512_20k_j3_aeenc5_scanonly_s2_step20000.npz 41b5624b9ef7
check $A/stage406/ce42.npz 5f2f9226934f
check $A/stage406/ce1.npz b34df00c46b2
check $A/stage406/ce2.npz cd284c0ab532
check $A/stage406/ae42.npz eebfb3e72881
check $A/stage406/ae1.npz 540bedce5ece
check $A/stage406/ae2.npz 524cd78c59be
check $A/stage330/joined/F16_s42.npz 8e14e1679c13
check $A/stage330/joined/F16_s1.npz 728fb4f9e34c
check $A/stage330/joined/F16_s2.npz 7fa6fdb5dec1
check $D/stage322/graph322.py 6ce140ecf5ff
check $D/stage320/graph320.py 1e56f5a786cf
check $A/bank_n4_96/manifest.csv 1a894f8a0403
check $A/stage112b/demographics.csv 143cb4c6fccb
check $A/stage112b/apoe.csv ab617cf2c3cd
check $A/stage115/upenn_plasma.csv 97cbdc819ff1
check $A/stage146/tables/tau_pet.csv dc842590a0ab
check $A/stage406/ids.npy 4536ed32a42e
export CUDA_VISIBLE_DEVICES= PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore PYTHONDONTWRITEBYTECODE=1 MALLOC_MMAP_MAX_=0 MALLOC_TRIM_THRESHOLD_=100000000000
export PYTHONPATH=$H:$D/stage418u:$D/stage409b:$D/stage406:$D/stage400:$D/stage384:$D/stage376:$D/stage371:$D/stage375:$D/stage344:$D/stage339:$D/stage328:$D/stage331:$D/stage323:$D/stage318:$D/stage317:$D/stage305:$D/stage304/quick:$D/stage281:$D/stage260:$D/stage251:$D/stage187:$D/stage208:$D/stage90:$D/stage355:$D/stage345:$D/stage343:$D/stage340:$D/stage330:$D/stage410:$D/stage322:$D/stage320:$D:out/regional_pilot_20261028/shim:.:$A/stage115/vendor
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
echo "$(date '+%F %T') START stage 433, $WHAT, on $(hostname); rules sha256 $(sha256sum "$H/RULES.md" | cut -c1-12)"
python - <<'END' || stop "a module comes from another place"
import importlib

for m, d in {'bio433': 'stage433', 'graph322': 'stage322', 'graph320': 'stage320', 'more_labels': 'stage187', 'biomarker_graph': 'stage187', 'adni_confounding': 'stage187', 'adni_anchors': 'stage187', 'score418u': 'stage418u', 'aside418': 'stage418u', 'cov418': 'stage418u', 'graph418': 'stage418u', 'graph331': 'stage331', 'pc331': 'stage331', 'score418p': 'stage418u', 'local418': 'stage418u', 'adni_audit': 'stage187', 'new_labels': 'stage187', 'real_k418': 'stage418u', 'levels_real418': 'stage418u', 'levels418': 'stage418u', 'one418': 'stage418u', 'layers409': 'stage409b', 'look418': 'stage418u', 'predict418': 'stage418u', 'adni410': 'stage410', 'spots355': 'stage355', 'read406': 'stage406', 'read400': 'stage400', 'read384': 'stage384', 'score376': 'stage376', 'all371': 'stage371', 'score375': 'stage375', 'plain317': 'stage317', 'fair344': 'stage344', 'one339': 'stage339', 'pairs328': 'stage328', 'ways323': 'stage323', 'score305': 'stage305', 'bias304': 'quick', 'both304': 'quick', 'core281': 'stage281', 'score281': 'stage281', 'code_to_code': 'stage187', 'swap_tests': 'stage187', 'panel_check': 'stage90', 'score260': 'stage260'}.items():
    f = importlib.import_module(m).__file__
    assert f.split("/")[-2] == d, (m, f)
END
step() { # COMMAND JOBS
    [ -e "$O/logs/$1.done" ] && return
    python "$H/bio433.py" "$1" "$O" --adni "$A" --jobs "$2" > "$O/logs/$1.log" 2>&1 || stop "$1: $(tail -n 1 "$O/logs/$1.log" | cut -c1-250)"
    [ "$1" = result ] || touch "$O/logs/$1.done"
    echo "$(date '+%F %T') $1: $(tail -n 1 "$O/logs/$1.log" | cut -c1-300)"
}
await() { # FILE OF THE OTHER JOB
    for _ in $(seq 720); do
        [ -e "$O/logs/$1.done" ] && return
        [ -e "$O/logs/graph.failed" ] && stop "the other job failed"
        sleep 10
    done
    stop "waited two hours for $1"
}
J=${S433_JOBS:-16}
if [ "$WHAT" = graph ]; then
    step codes 1
    step people 1
    step graph "$J"
    step nodes "$J"
else
    await people
    step reads "$J"
    step links "$J"
    if [ ! -e "$O/logs/again.done" ]; then
        for n in {c,e,q,r,a,b,w}{42,1,2}; do echo "$n"; done | xargs -P "$J" -I @ sh -c '[ -e "$O/again/@.npz" ] || python "$H/again433.py" count "$O" --adni "$A" --name @' > "$O/logs/again.log" 2>&1 || stop "again: $(tail -n 1 "$O/logs/again.log" | cut -c1-250)"
        python "$H/again433.py" links "$O" --adni "$A" >> "$O/logs/again.log" 2>&1 || stop "again links: $(tail -n 1 "$O/logs/again.log" | cut -c1-250)"
        touch "$O/logs/again.done"
        echo "$(date '+%F %T') again: $(tail -n 1 "$O/logs/again.log")"
    fi
    await nodes
    step result 1
    python "$H/again433.py" compare "$O" > "$O/logs/compare.log" 2>&1 || stop "compare: $(tail -n 1 "$O/logs/compare.log" | cut -c1-250)"
fi
n=$(cat "$O"/*.json "$O"/*.txt "$O"/again/links.json "$O"/logs/*.log 2> /dev/null | grep -a -c -E '[0-9]{3}_S_[0-9]{3,5}' || true)
[ "$n" = 0 ] || stop "the outputs hold a subject ID ($n lines)"
echo "$(date '+%F %T') JOB DONE $WHAT"
