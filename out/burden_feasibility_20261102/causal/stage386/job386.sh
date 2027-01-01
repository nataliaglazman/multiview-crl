#!/bin/bash
# Stage 386, ONE CPU job (rules: RULES.md): reads the saved region codes, chooses a way of combining inside the 710, scores the 272 once, names places, recounts. Nothing is trained.
# Group results only; it refuses to finish if an output holds a subject ID. Always exits 0 (a non-zero exit makes Run:ai start the pod again); the last line says how it ended.
# A pod that starts again keeps the steps that are done.      bash out/burden_feasibility_20261102/stage386/job386.sh
set -uo pipefail
cd "$(dirname "$0")/../../.." || exit 0
D=out/burden_feasibility_20261102
A=$D/adni O=$D/adni/stage386 H=$D/stage386 JOBS=8
stop() { echo "$(date '+%F %T') JOB FAILED: $*"; exit 0; }
for pair in stage386/RULES.md:4652983a7c06 stage386/ways386.py:1f5fa78fb71e stage386/combine386.py:7a2926b949bd stage386/recount386.py:7a7177e1b8d7 stage386/measures371.json:fc3a1a5683bf stage386/saved386.json:e9462605544f adni/bank_n4_64/manifest.csv:23f7a76184c5 adni/stage105/anchors.csv:9b483b2b54c1 adni/stage138/freesurfer.csv:c121d1fd11f4 stage156/added_value.py:87aa5e98256d stage156/adni_anchors.py:da8b2c4ebbc8 stage156/adni_audit.py:c9dd99300fd3 stage156/adni_confounding.py:d63605f56b51 stage156/biomarker_graph.py:b1cf8e46d59c stage156/code_to_code.py:161ddf192cb7 stage156/crop_gate.py:d4801e5f2af2 stage156/measure_names.json:f77dc4947c20 stage156/more_labels.py:d340517cffae stage156/name_content.py:fcbf9d40fcc7 stage156/own_parts.py:11daf0021267 stage156/region_adni.py:b17ff8214bdd stage156/shared_measures.py:bc51d9a6b49d stage179/score179.py:79819b41b4bd stage187/adni_anchors.py:da8b2c4ebbc8 stage187/adni_confounding.py:d63605f56b51 stage187/code_to_code.py:161ddf192cb7 stage187/measure_names.json:f77dc4947c20 stage187/own_parts.py:11daf0021267 stage187/shared_measures.py:bc51d9a6b49d stage225/score225.py:f23176914239 stage226/score226.py:ced84a77793f stage232/score232.py:430e7be60190 stage251/score251.py:ed7f0c2d2c2e stage260/score260.py:1b4d75bfdf3e stage263/score263.py:a3cffc96fee1 stage281/core281.py:f670bf5e227f stage281/score281.py:89e58ef37959 stage304/quick/both304.py:584935bd9093 stage320/graph320.py:1e56f5a786cf stage320/homes.json:79fd0faa6c4d stage322/graph322.py:6ce140ecf5ff stage361/group_regions.py:164f3dff5a57 stage361/groups361.py:7ea408484fbf stage90/panel_check.py:92e7c6423f08; do
    [ "$(sha256sum "$D/${pair%%:*}" 2> /dev/null | cut -c1-12)" = "${pair##*:}" ] || stop "${pair%%:*} is not ${pair##*:}"
done
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore PYTHONDONTWRITEBYTECODE=1
READ=$H:$D/stage304/quick:$D/stage281:$D/stage260:$D/stage251:$D/stage187:$D/stage90:$D:out/regional_pilot_20261028/shim:.
PLACE=$H:$D/stage361:$D/stage322:$D/stage320:$D/stage263:$D/stage232:$D/stage226:$D/stage225:$D/stage179:$D/stage156:$D/stage90:$D:out/regional_pilot_20261028/shim:.
IN=(--adni "$A" --anchors "$A/stage105/anchors.csv" --freesurfer "$A/stage138/freesurfer.csv" --manifest "$A/bank_n4_64/manifest.csv")
mkdir -p "$O/logs"
echo "$(date '+%F %T') START stage 386 on $(hostname); rules $(sha256sum "$H/RULES.md" | cut -c1-64)"
step() { # NAME FILE PATHS COMMAND...: kept if its file is there
    local name=$1 file=$2 paths=$3; shift 3
    [ -s "$file" ] && { echo "$(date '+%F %T') $name was done before"; return 0; }
    PYTHONPATH=$paths python "$@" > "$O/logs/$name.log" 2>&1 || stop "$name: $(tail -n 1 "$O/logs/$name.log" | cut -c1-200)"
    [ -s "$file" ] || stop "$name wrote nothing"
    echo "$(date '+%F %T') $name done"; grep -E '^(PEOPLE|G[0-9]|CHOSEN|SCORED|RECOUNT)' "$O/logs/$name.log" | cut -c1-300
}
C=$H/combine386.py
step gate "$O/gate.json" "$READ" "$C" gate "$O/gate.json" "${IN[@]}" --jobs $JOBS
step choose "$O/choice.json" "$READ" "$C" choose "$O/choice.json" "${IN[@]}" --jobs $JOBS
for f in gate choice; do python -c "import json, sys; sys.exit(not json.load(open('$O/$f.json'))['passes'])" || stop "the gate in $f.json fails"; done
[ -s "$O/choice.sha256" ] || (cd "$O" && sha256sum choice.json > choice.sha256)
(cd "$O" && sha256sum -c --quiet choice.sha256) || stop "the choice changed after it was written down"
echo "the choice, before the 272 are scored: $(cat "$O/choice.sha256")"
step score "$O/score.npz" "$READ" "$C" score "$O/score.npz" --choice "$O/choice.json" --gate "$O/gate.json" "${IN[@]}" --jobs $JOBS
step where "$O/where.json" "$PLACE" "$C" where "$O/where.json" "${IN[@]}" --where-manifest "$A/bank_n4_96/manifest.csv" --homes "$D/stage320/homes.json" --measure-names "$D/stage156/measure_names.json" --ref361 "$A/stage361/score.json" --jobs $JOBS
python -c "import json, sys; sys.exit(not json.load(open('$O/where.json'))['passes'])" || stop "gate G5 fails"
PYTHONPATH=$READ python "$C" rule "$O/gate.json" "$O/choice.json" "$O/score.npz" "$O/where.json" --out "$O/rule.txt" --json "$O/result.json" > "$O/logs/rule.log" 2>&1 || stop "rule: $(tail -n 1 "$O/logs/rule.log" | cut -c1-200)"
step recount "$O/recount.json" "$READ" "$H/recount386.py" "$O/recount.json" --choice "$O/choice.json" --result "$O/result.json" --where "$O/where.json" "${IN[@]}" --jobs $JOBS
for f in "$O"/*.json "$O"/*.txt "$O"/logs/*.log; do
    if grep -qaE '[0-9]{3}_S_[0-9]{3,5}' "$f"; then stop "$f holds a subject ID"; fi
done
grep -q '^RECOUNT AGREES' "$O/logs/recount.log" || stop "the recount disagrees"
echo "$(date '+%F %T') JOB DONE"
