#!/bin/bash
# Stage 446 (rules: RULES.md). One processor job on saved codes, nothing is trained.   bash out/burden_feasibility_20261102/stage446/job446.sh
# Files with one row a person stay in adni/stage446/local. Always exits 0; the last line says how it ended. A pod that is started again keeps what is done.
set -uo pipefail
cd "$(dirname "$0")/../../.." || exit 0
D=out/burden_feasibility_20261102; A=$D/adni O=$D/adni/stage446 H=$D/stage446 J=${S446_JOBS:-30}
mkdir -p "$O/logs" "$O/local"
stop() { echo "$(date '+%F %T') JOB FAILED: $*"; exit 0; }
check() { [ "$(sha256sum "$1" 2> /dev/null | cut -c1-12)" = "$2" ] || stop "$1 is not the checked $2"; }
(cd "$H" && sha256sum -c --quiet frozen.sha256) || stop "a frozen file changed"
(cd "$D/stage434" && sha256sum -c --quiet frozen.sha256) || stop "a file of stage 434 changed"
check $D/stage325/graph325.py 8489d12fec31
check $D/stage322/graph322.py 6ce140ecf5ff
check $D/stage320/graph320.py 1e56f5a786cf
check $D/stage320/homes.json 79fd0faa6c4d
check $D/stage263/score263.py a3cffc96fee1
check $D/stage232/score232.py 430e7be60190
check $D/stage226/score226.py ced84a77793f
check $D/stage225/score225.py f23176914239
check $D/stage179/score179.py 79819b41b4bd
check $D/stage156/region_adni.py b17ff8214bdd
check $D/stage156/adni_anchors.py da8b2c4ebbc8
check $D/stage156/adni_audit.py c9dd99300fd3
check $D/stage156/code_to_code.py 161ddf192cb7
check $D/stage156/crop_gate.py d4801e5f2af2
check $D/stage156/name_content.py fcbf9d40fcc7
check $D/stage156/own_parts.py 11daf0021267
check $D/stage156/shared_measures.py bc51d9a6b49d
check $D/stage156/more_labels.py d340517cffae
check $D/stage156/biomarker_graph.py b1cf8e46d59c
check $D/stage156/adni_confounding.py d63605f56b51
check $D/stage156/added_value.py 87aa5e98256d
check $A/stage105/anchors.csv 9b483b2b54c1
check $A/stage138/freesurfer.csv c121d1fd11f4
check $A/stage384/ids.npy 4536ed32a42e
check $A/bank_n4_96/train_ids.npy 75fa26fdff79
check $A/bank_n4_96/val_ids.npy 2c84afdfa704
check $A/bank_n4_96/test_ids.npy 110f6930ec07
check $A/bank_n4_96/manifest.csv 1a894f8a0403
check $A/stage112b/demographics.csv 143cb4c6fccb
check $A/stage112b/apoe.csv ab617cf2c3cd
check $A/stage115/upenn_plasma.csv 97cbdc819ff1
check $A/stage433/people.npz 558a939c73c8
check $A/stage146/tables/adas.csv fd04d48410fd
check $A/stage146/tables/cdr.csv 962786d3e74e
check $A/stage146/tables/faq.csv 49ab98e9fa8f
check $A/stage146/tables/moca.csv f555ded16a51
check $A/stage146/tables/neurobat.csv 86ea64009561
check $A/stage146/tables/tau_pet.csv dc842590a0ab
check $A/stage173/tables/UCBERKELEY_AMY_6MM_10Dec2026.csv 177e839ba3cd
check $A/stage173/tables/VITALS_10Dec2026.csv 4d469f46290f
check $A/stage115/mmse.csv 448f5fd81875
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
check $A/stage305/joined/R512_s42.npz f029bdc77ad7
check $A/stage305/joined/R512_s1.npz 09cadd78472d
check $A/stage305/joined/R512_s2.npz 07a93aa4d33b
check $A/stage115/vendor/causallearn/utils/PCUtils/SkeletonDiscovery.py ef41baac36a2
export CUDA_VISIBLE_DEVICES= PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore PYTHONDONTWRITEBYTECODE=1 MALLOC_MMAP_MAX_=0 MALLOC_TRIM_THRESHOLD_=100000000000
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH=$H:$D/stage434:$D/stage361:$D/stage325:$D/stage322:$D/stage320:$D/stage263:$D/stage232:$D/stage226:$D/stage225:$D/stage179:$D/stage156:$D/stage90:$D:out/regional_pilot_20261028/shim:.:$A/stage115/vendor
echo "$(date '+%F %T') START stage 446 on $(hostname); rules sha256 $(sha256sum "$H/RULES.md" | cut -c1-12)"
step() {
    [ -e "$O/logs/$1.done" ] && return
    if [ "$1" = second ]; then
        python "$H/second446.py" "$O" --adni "$A" --anchors "$A/stage105/anchors.csv" --manifest "$A/bank_n4_96/manifest.csv" --freesurfer "$A/stage138/freesurfer.csv" --jobs "$J" > "$O/logs/$1.log" 2>&1
    else python "$H/parcels446.py" "$1" "$O" --adni "$A" --jobs "$J" > "$O/logs/$1.log" 2>&1; fi || stop "$1: $(tail -n 1 "$O/logs/$1.log" | cut -c1-250)"
    touch "$O/logs/$1.done"
    echo "$(date '+%F %T') $1: $(tail -n 2 "$O/logs/$1.log" | tr '\n' ' ' | cut -c1-500)"
}
python "$H/self446.py" > "$O/logs/self.log" 2>&1 || stop "self test: $(tail -n 1 "$O/logs/self.log" | cut -c1-200)"
for s in blocks choose known pairs places arrows readings style real second result; do step $s; done
n=$(cat "$O"/*.json "$O"/logs/*.log 2> /dev/null | grep -a -c -E '[0-9]{3}_S_[0-9]{3,5}' || true)
[ "$n" = 0 ] || stop "the outputs hold a subject ID ($n lines)"
echo "$(date '+%F %T') JOB DONE"
