#!/bin/bash
# Rehearsal of stage 365 on this PC with made-up people (stage 323's world323d.py): the real job script in a mock checkout. Only the data files'
# checksums, the workers (6) and their threads (1) differ. The made-up data has 6 sets and 170 held-out people.
#   bash mock_s365.sh FOLDER MADE         # FOLDER must not exist; MADE: a folder with world323d's adni/ and stage 323d's parts in it
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
export REAL=/home/ng24/miniconda3/envs/monai_env/bin/python W=$1
[ ! -e "$W" ] || { echo "$W exists"; exit 1; }
CAUSAL=$(dirname "$HERE") STUDY=$(dirname "$(dirname "$HERE")") ROOT=$(cd "$HERE/../../../.." && pwd)
export P=$CAUSAL
D=out/burden_feasibility_20261102 B=$W/$D
mkdir -p "$W/bin" "$W/tmp" "$B/stage365"
export TMPDIR=$W/tmp PYTHONDONTWRITEBYTECODE=1
fail() { echo "MOCK FAILED: $*"; exit 1; }
while read -r _ f _; do
    f=${f#\$D/}
    mkdir -p "$B/$(dirname "$f")"
    for from in "$CAUSAL/$f" "$STUDY/$f" "$STUDY/$(basename "$f")" "$CAUSAL/$(basename "$f")"; do [ -e "$from" ] && break; done
    cp "$from" "$B/$f" || fail "no $f on this PC"
done < <(grep -E '^check \$D/' "$HERE/job_s365.sh")
for x in bank batch_price code_audit compress_code detector holds own_directions warm; do cp "$STUDY/$x.py" "$B/"; done
cp "$STUDY/chart_check.py" "$B/stage90/" && cp "$CAUSAL/stage187/diagnosis.py" "$B/stage187/"
for x in data training models utils eval; do ln -s "$ROOT/$x" "$W/$x"; done
mkdir -p "$W/out/regional_pilot_20261028" && ln -s "$ROOT/out/regional_pilot_20261028/shim" "$W/out/regional_pilot_20261028/shim"
cp -a "$2/adni" "$B/adni" && mv "$B/adni/measures.json" "$B/stage304/quick/measures.json"
for f in stage105/anchors.csv stage138/freesurfer.csv bank_n4_64/manifest.csv stage112b/demographics.csv stage112b/apoe.csv \
    stage115/upenn_plasma.csv stage115/mmse.csv stage146/tables/x stage173/tables/x stage208/tables/ADNI_PICSLASHS_14Dec2026.csv; do
    mkdir -p "$B/adni/$(dirname $f)" && touch "$B/adni/$f"
done
(cd "$B/adni/stage323d/parts" && sha256sum *.npz) > "$B/stage365/parts323d.sha256"
while IFS= read -r line; do
    case "$line" in
        'check $A/'* | 'check $D/stage304/quick/measures.json'* | 'check $D/stage365/parts323d'*)
            f=$(awk '{print $2}' <<< "$line") p=${f/\$A/$B/adni} p=${p/\$D/$B}
            echo "check $f $(sha256sum "$p" | cut -c1-12)" ;;
        *) echo "$line" ;;
    esac
done < "$HERE/job_s365.sh" | sed -e 's/-P 8 /-P 6 /' -e 's/THREADS=4/THREADS=1/g' > "$B/stage365/job_s365.sh"
cat > "$W/bin/python" <<'PY'
#!/bin/bash
[ "$1" = - ] && exec "$REAL" "$@"
if [ -n "${MOCK_FAIL:-}" ] && grep -q "$MOCK_FAIL" <<< "$*"; then echo "ValueError: made up"; exit 1; fi
PYTHONPATH=$PYTHONPATH:$P/stage318 exec "$REAL" "$P/stage318/world318.py" driver "$@"
PY
chmod +x "$W/bin/python"
export PATH=$W/bin:$PATH
unset PYTHONPATH
cd "$W" || exit 1
job="bash $D/stage365/job_s365.sh"
MOCK_FAIL='how FLAIR --code W ' $job > "$W/broken.log" 2>&1 || fail "a failed part must still exit 0"
tail -n 1 "$W/broken.log" | grep -q "FIVE TOGETHER FAILED: a part failed: ValueError: made up" || fail "broken: $(tail -n 1 "$W/broken.log")"
(cd "$B/adni/stage365/parts" && stat -c '%n %Y %i' *.npz) > "$W/kept.txt"
$job > "$W/whole.log" 2>&1 || fail "exit code"
tail -n 1 "$W/whole.log" | grep -q "FIVE TOGETHER DONE" || fail "whole: $(tail -n 1 "$W/whole.log")"
(cd "$B/adni/stage365/parts" && stat -c '%n %Y %i' *.npz) | grep -cxFf "$W/kept.txt" | grep -qx "$(wc -l < "$W/kept.txt")" || fail "a finished part was made again"
echo "a failed part is reported; the second start keeps the $(wc -l < "$W/kept.txt") finished parts and ends in DONE"
echo "made up: 012_S_3456" > "$B/adni/stage365/logs/extra.log"
$job 2>&1 | tail -n 1 | grep -q "FIVE TOGETHER FAILED: the outputs hold a subject ID (1 lines)" || fail "a subject ID was let through"
rm "$B/adni/stage365/logs/extra.log"
f=$B/adni/stage323d/parts/both_R_0of6.npz; cp "$f" "$W/tmp/good.npz"; printf x >> "$f"
$job 2>&1 | tail -n 1 | grep -q "FIVE TOGETHER FAILED: stage 323's parts are not the checked ones" || fail "a changed part was let through"
cp "$W/tmp/good.npz" "$f"
echo "a subject ID in a log and a changed stage 323 part are refused"
echo "MOCK PASSED"
