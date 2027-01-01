"""Stage 350: writes job_score.sh: the checks of stage 339's and stage 333's scoring jobs that matter here, this stage's files, and both scorers."""
import hashlib
import re
from pathlib import Path

H = Path(__file__).resolve().parent
sha = lambda f: hashlib.sha256((H / f).read_bytes()).hexdigest()[:12]
old = {}
for x in (H.parent / "stage339/job_s339.sh").read_text().splitlines():
    m = re.fullmatch(r"check (\S+) (\S{12})", x)
    if m and not re.search(r"/stage(313|315|175)/|P32_s0|W512_s0", m[1]):
        old[m[1]] = m[2]
for pair in re.findall(r"(stage\d+/\w+\.py):(\w{12})", (H.parent / "stage333/job_score.sh").read_text()):
    if not re.match(r"stage(333|330|222)/", pair[0]):
        assert old.setdefault(f"$D/{pair[0]}", pair[1]) == pair[1], pair
for f in ("score350.py", "one350.py", "net350.py", "rules350.md"):
    old[f"$D/stage350/{f}"] = sha(f)
checks = "\n".join(f"check {k} {v}" for k, v in sorted(old.items()))
(H / "job_score.sh").write_text(r"""#!/bin/bash
# Stage 350 (rules: causal/stage350/NOTES.md): one CPU job, nothing trained; written by make_job.py. Joins the sixteen networks, reads them beside ER and R_stop, then the
# bias and graph tests. Writes adni/stage350/ (mock: adni/stage350/mock/): group results only; it refuses to finish if an output holds a subject ID. Always exits 0, because
# a non-zero exit makes Run:ai start the pod again; the last line says how it ended. A pod that is started again keeps the parts that are done.
#   bash out/burden_feasibility_20261102/stage350/job_score.sh mock|real
set -uo pipefail
cd "$(dirname "$0")/../../.." || exit 0
export D=out/burden_feasibility_20261102
export A=$D/adni H=$D/stage350
stop() { echo "$(date '+%F %T') SCORING FAILED: $*"; exit 0; }
case "${1:-}" in mock) export O=$A/stage350/mock; mock=--mock ;; real) export O=$A/stage350; mock="" ;; *) stop "say mock or real" ;; esac
export T=$(mktemp -d)
trap 'rm -rf "$T"' EXIT
check() { # FILE SHA
    [ "$(sha256sum "$1" 2> /dev/null | cut -c1-12)" = "$2" ] || stop "$1 is not the checked $2"
}
@CHECKS@
echo "$(date '+%F %T') stage 350 scoring ($1) on $(hostname); rules sha256 $(sha256sum "$H/rules350.md" | cut -c1-64)"
mkdir -p "$O/logs" "$O/parts"
export PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore PYTHONDONTWRITEBYTECODE=1
threads() { export OMP_NUM_THREADS=$1 OPENBLAS_NUM_THREADS=$1 MKL_NUM_THREADS=$1 THREADS=$1; }
SHIM=out/regional_pilot_20261028/shim:.

# 1. reading: stage 317's modules
READ=$H:$D/stage317:$D/stage305:$D/stage281:$D/stage260:$D/stage222:$D/stage251:$D/stage187:$D/stage288:$D/stage90:$D:$SHIM
tables=(--anchors "$A/stage105/anchors.csv" --freesurfer "$A/stage138/freesurfer.csv" --manifest "$A/bank_n4_64/manifest.csv")
threads 4
PYTHONPATH=$READ python -c "import core281, score260, score288, score305, plain317, own_parts, shared_measures, adni_anchors, width
for m, s in ((core281, 281), (score260, 260), (score288, 288), (score305, 305), (plain317, 317), (own_parts, 187), (shared_measures, 187), (adni_anchors, 187), (width, 187)):
    assert f'/stage{s}/' in m.__file__, m.__file__" || stop "a module comes from another stage"
PYTHONPATH=$READ python "$H/score350.py" join "$A" $mock > "$O/logs/join16.log" 2>&1 || stop "join: $(tail -n 1 "$O/logs/join16.log" | cut -c1-200)"
cat "$O/logs/join16.log"
for i in 0 1 2 3; do PYTHONPATH=$READ python "$H/score350.py" read "$A" $mock --part "$i/4" "${tables[@]}" > "$O/logs/read$i.log" 2>&1 & done
wait
for i in 0 1 2 3; do grep -q '^READ' "$O/logs/read$i.log" || echo "part $i did not finish: $(tail -n 1 "$O/logs/read$i.log" | cut -c1-160)"; done
threads 16
PYTHONPATH=$READ python "$H/score350.py" score "$O/score.json" "$A" $mock "${tables[@]}" > "$O/logs/score.log" 2>&1 || stop "score: $(tail -n 1 "$O/logs/score.log" | cut -c1-200)"
echo "$(date '+%F %T') reading done"

# 2. bias and graph: stage 339's modules
export PYTHONPATH=$H:$D/stage339:$D/stage328:$D/stage331:$D/stage323:$D/stage318:$D/stage305:$D/stage304/quick:$D/stage281:$D/stage260:$D/stage251:$D/stage187:$D/stage208:$D/stage90:$D:$SHIM:$A/stage115/vendor
threads 2
python - <<'END' || stop "a module comes from another place"
import importlib

for m, d in {"one339": "stage339", "pairs328": "stage328", "graph331": "stage331", "pc331": "stage331", "codes323": "stage323", "ways323": "stage323", "check318": "stage318", "bias304": "quick", "both304": "quick",
             "core281": "stage281", "score305": "stage305"}.items():
    f = importlib.import_module(m).__file__
    assert f.split("/")[-2] == d, (m, f)
END
one() { # TEST CODE HOW CHUNK: written whole or not at all; kept if it is there
    f=$1_$2_$3_${4/\//of}
    [ -s "$O/parts/$f.npz" ] && return 0
    python "$H/one350.py" "$1" "$T/$f.npz" --kind "$2" --how "$3" --chunk "$4" --w16 "$O/joined/W16_s0.npz" \
        --measures "$D/stage304/quick/measures.json" --adni "$A" --bank2 "$A/bank_n4_96" --anchors "$A/stage105/anchors.csv" --freesurfer "$A/stage138/freesurfer.csv" \
        --manifest "$A/bank_n4_64/manifest.csv" --demographics "$A/stage112b/demographics.csv" --apoe "$A/stage112b/apoe.csv" --plasma "$A/stage115/upenn_plasma.csv" \
        --mmse "$A/stage115/mmse.csv" --tables146 "$A/stage146/tables" --tables173 "$A/stage173/tables" --ashs "$A/stage208/tables/ADNI_PICSLASHS_14Dec2026.csv" \
        > "$O/logs/$f.log" 2>&1 && cp "$T/$f.npz" "$O/parts/.$f.$(hostname)" && mv "$O/parts/.$f.$(hostname)" "$O/parts/$f.npz"
}
export -f one
parts() { python "$H/one350.py" list; } # TEST CODE HOW CHUNK
[ "$(parts | wc -l)" = 77 ] || stop "the list of parts"
parts | xargs -P 14 -L 1 bash -c 'one "$@"' _ || stop "a part failed: $(tail -q -n 1 "$O"/logs/bias_*.log "$O"/logs/graph_*.log | grep -v '^PART' | head -n 2 | cut -c1-160 | tr '\n' ' ')"
python "$H/one350.py" join "$O/result.json" $mock --parts "$O/parts" --measures "$D/stage304/quick/measures.json" --adni "$A" > "$O/logs/join.log" 2>&1 || stop "join: $(tail -n 1 "$O/logs/join.log" | cut -c1-200)"
n=$(cat "$O/score.json" "$O/result.json" "$O"/logs/*.log | grep -a -c -E '[0-9]{3}_S_[0-9]{3,5}' || true)
[ "$n" = 0 ] || stop "the outputs hold a subject ID ($n lines)"

# 3. the rules
PYTHONPATH=$READ python "$H/score350.py" rules "$O/score.json" --summary "$O/rules_reading.txt" || stop "a gate of the reading fails"
python "$H/one350.py" rule "$O/result.json" --out "$O/rules_bias_graph.txt" || stop "a gate of the bias or graph test fails"
echo "$(date '+%F %T') SCORING DONE ($1)"
""".replace("@CHECKS@", checks))
print("job_score.sh:", len(old), "files checked")
