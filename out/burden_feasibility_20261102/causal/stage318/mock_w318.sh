#!/bin/bash
# Rehearsal of stage 318, part 2, on this PC with made-up people (world318.py): the real submit script, job and watcher, with stand-ins for ssh, scp and
# runai. Only the data files' checksums, the measure list, the workers (3) and their threads (1) differ from the real job.
#   bash mock_w318.sh FOLDER        # FOLDER must not exist; about three minutes on the loaded PC
# Three runs side by side: whole (submitted, watched, copied back), broken (killed half-way, then a part fails, then finished; its report must
# equal whole's and the finished parts must be kept) and damaged (a wrong code file is refused; then a subject ID in a log is refused).
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
export REAL=/home/ng24/miniconda3/envs/monai_env/bin/python W=$1 HERE
[ ! -e "$W" ] || { echo "$W exists"; exit 1; }
CAUSAL=$(dirname "$HERE") STUDY=$(dirname "$(dirname "$HERE")") ROOT=$(cd "$HERE/../../../.." && pwd)
D=out/burden_feasibility_20261102
mkdir -p "$W/bin" "$W/tmp" "$W/first/$D"
export TMPDIR=$W/tmp PYTHONWARNINGS=ignore
fail() { echo "MOCK FAILED: $*"; exit 1; }

# the checkout: the job's own list of code files, taken from this PC, and the made-up adni folder
B=$W/first/$D
while read -r _ f _; do
    f=${f#\$D/}
    mkdir -p "$B/$(dirname "$f")"
    for from in "$CAUSAL/$f" "$STUDY/$f" "$STUDY/$(basename "$f")" "$CAUSAL/$(basename "$f")"; do [ -e "$from" ] && break; done  # the cluster keeps some elsewhere
    cp "$from" "$B/$f" || fail "no $f on this PC"
done < <(grep -E '^check \$D/' "$HERE/job_w318.sh" | grep -v -E "stage318/(why|check)318")
# files the pinned ones import, where the cluster keeps them (listed there on 22 December)
for x in bank batch_price code_audit compress_code detector holds own_directions warm; do cp "$STUDY/$x.py" "$B/"; done
cp "$STUDY/chart_check.py" "$B/stage90/" && cp "$CAUSAL/stage187/diagnosis.py" "$B/stage187/"
for x in data training models utils eval; do ln -s "$ROOT/$x" "$W/first/$x"; done
mkdir -p "$W/first/out/regional_pilot_20261028" && ln -s "$ROOT/out/regional_pilot_20261028/shim" "$W/first/out/regional_pilot_20261028/shim"
P=$CAUSAL
WORLD=$HERE:$P/stage305:$P/stage304/quick:$P/stage281:$P/stage260:$P/stage251:$P/stage187:$P/stage208:$P/stage90:$STUDY:$ROOT/out/regional_pilot_20261028/shim:$ROOT
export WORLD
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 PYTHONPATH=$WORLD $REAL "$HERE/world318.py" make "$B" better > "$W/make.log" 2>&1 || fail "make: $(tail -n 1 "$W/make.log")"
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 PYTHONPATH=$WORLD $REAL "$HERE/world318.py" part2 "$B" >> "$W/make.log" 2>&1 || fail "part2: $(tail -n 1 "$W/make.log")"
mv "$B/adni/measures.json" "$B/stage304/quick/measures.json"
for f in bank_n4_96/train_t1.npy stage105/anchors.csv stage138/freesurfer.csv bank_n4_64/manifest.csv stage112b/demographics.csv stage112b/apoe.csv \
    stage115/upenn_plasma.csv stage115/mmse.csv stage146/tables/x stage173/tables/x stage208/tables/ADNI_PICSLASHS_14Dec2026.csv; do
    mkdir -p "$B/adni/$(dirname $f)" && touch "$B/adni/$f"
done

# the job with the made-up files' checksums, three workers and one thread each
mkdir "$W/pc" && cp "$HERE"/{why318.py,check318.py,bias318.py,wait_w318.sh,submit_w318.sh} "$W/pc/"
while IFS= read -r line; do
    case "$line" in
        'check $A/'* | 'check $D/stage304/quick/measures.json'*)
            f=$(awk '{print $2}' <<< "$line") p=${f/\$A/$B/adni} p=${p/\$D/$B}
            echo "check $f $(sha256sum "$p" | cut -c1-12)" ;;
        *) echo "$line" ;;
    esac
done < "$HERE/job_w318.sh" | sed -e 's/-P 8 /-P 3 /' -e 's/THREADS=4/THREADS=1/g' > "$W/pc/job_w318.sh"
diff "$HERE/job_w318.sh" "$W/pc/job_w318.sh" | grep '^>' | sed 's/ [0-9a-f]\{12\}$//' > "$W/changed.txt"
c="CHECKED"; for f in why318.py check318.py job_w318.sh wait_w318.sh; do c="$c $f $(sha256sum "$W/pc/$f" | cut -c1-12)"; done; echo "$c" > "$W/pc/checks_w.txt"

# the stand-ins
cat > "$W/bin/python" <<'PY'
#!/bin/bash
[ "$1" = - ] && exec "$REAL" "$@"
if [ -n "${MOCK_FAIL:-}" ] && grep -q "$MOCK_FAIL" <<< "$*"; then echo "ValueError: made up"; exit 1; fi
PYTHONPATH=$PYTHONPATH:$HERE exec "$REAL" "$HERE/world318.py" driver "$@"
PY
cat > "$W/bin/ssh" <<'SH'
#!/bin/bash
while [ "$1" = -o ]; do shift 2; done
shift
exec bash -c "$(sed "s,/nfs/home/nglazman/crl-2/multiview-crl,$W/whole,g" <<< "$*")"
SH
cat > "$W/bin/scp" <<'SH'
#!/bin/bash
[ "$1" = -q ] && shift
while [ "$1" = -o ]; do shift 2; done
exec cp "$(sed "s,^aicheadnode:/nfs/home/nglazman/crl-2/multiview-crl,$W/whole," <<< "$1")" "$(sed "s,^aicheadnode:/nfs/home/nglazman/crl-2/multiview-crl,$W/whole," <<< "$2")"
SH
cat > "$W/bin/runai" <<'SH'
#!/bin/bash
echo "$*" >> "$W/runai.txt"
case "$3" in list) echo "no workloads" ;; submit) setsid bash -c "${!#}" > "$W/pod.log" 2>&1 < /dev/null & ;; esac
SH
chmod +x "$W"/bin/*
cp -a "$W/first" "$W/broken" && cp -a "$W/first" "$W/damaged" && mv "$W/first" "$W/whole"
export PATH=$W/bin:$PATH
unset PYTHONPATH

whole() {
    cd "$W/pc" || return 1
    [ "$(DRY=1 bash submit_w318.sh | tail -n 1)" = "checks passed: inputs present, logged in, no such job or folder" ] || fail "whole: the dry run"
    [ ! -e "$W/whole/$D/stage318/job_w318.sh" ] || fail "whole: the dry run left a folder"
    S318_HOME=$W/pc S318_POLL=2 bash submit_w318.sh > "$W/submit.log" 2>&1 || fail "whole: $(tail -n 1 "$W/submit.log")"
    while kill -0 "$(cat wait_w.pid)" 2> /dev/null; do sleep 1; done
    grep -q "PASSES" wait_w.log || fail "whole: $(tail -n 2 wait_w.log)"
    again=$(bash submit_w318.sh 2>&1)
    grep -q "^REFUSED: part 2 already exists" <<< "$again" || fail "whole: a second submission was not refused: $again"
    echo "whole: submitted, finished, copied back"
}
broken() {
    local Q=$W/broken/$D n
    mkdir -p "$Q/stage318" && cp "$W/pc/job_w318.sh" "$W/pc/why318.py" "$W/pc/check318.py" "$Q/stage318/"
    cd "$W/broken" || return 1
    setsid bash $D/stage318/job_w318.sh > "$W/broken.log" 2>&1 < /dev/null &
    local pid=$!
    for _ in $(seq 400); do n=$(ls "$Q/adni/stage318/why/parts" 2> /dev/null | grep -c npz); [ "$n" -ge 2 ] && break; kill -0 "$pid" 2> /dev/null || break; sleep .2; done
    [ "$n" -ge 2 ] || fail "broken: $(tail -n 1 "$W/broken.log")"
    kill -KILL -- "-$pid"; wait "$pid" 2> /dev/null
    grep -q DONE "$W/broken.log" && fail "broken: it finished before it was killed"
    (cd "$Q/adni/stage318/why/parts" && stat -c '%n %Y %i' *.npz) > "$W/kept.txt"
    MOCK_FAIL=two_FLAIR_R bash $D/stage318/job_w318.sh >> "$W/broken.log" 2>&1 || fail "broken: a failed part must still exit 0"
    tail -n 1 "$W/broken.log" | grep -q "WHY TEST FAILED: a part failed: ValueError: made up" || fail "broken: $(tail -n 1 "$W/broken.log")"
    bash $D/stage318/job_w318.sh >> "$W/broken.log" 2>&1 || fail "broken: exit code"
    tail -n 1 "$W/broken.log" | grep -q "WHY TEST DONE" || fail "broken: $(tail -n 1 "$W/broken.log")"
    (cd "$Q/adni/stage318/why/parts" && stat -c '%n %Y %i' *.npz) | grep -cxFf "$W/kept.txt" | grep -qx "$(wc -l < "$W/kept.txt")" || fail "broken: a finished part was made again"
    echo "broken: killed after $(wc -l < "$W/kept.txt") parts, one failed part, then finished; the $(wc -l < "$W/kept.txt") parts were kept"
}
damaged() {
    local Q=$W/damaged/$D f
    mkdir -p "$Q/stage318" && cp "$W/pc/job_w318.sh" "$W/pc/why318.py" "$W/pc/check318.py" "$Q/stage318/"
    cd "$W/damaged" || return 1
    f=$D/adni/stage305/joined/R512_s1.npz
    cp $f "$W/tmp/good.npz" && printf x >> $f
    bash $D/stage318/job_w318.sh > "$W/damaged.log" 2>&1 || fail "damaged: exit code"
    grep -q "WHY TEST FAILED: $f is not the checked" "$W/damaged.log" && [ ! -e "$Q/adni/stage318/why" ] || fail "damaged: not refused"
    cp "$W/tmp/good.npz" $f
    echo "damaged: a wrong code file is refused"
}
whole & a=$!; broken & b=$!; damaged & c=$!
bad=0; for p in $a $b $c; do wait $p || bad=1; done
[ $bad = 0 ] || exit 1
cmp "$W/whole/$D/adni/stage318/why/rule.txt" "$W/pc/out_why/rule.txt" && cmp "$W/whole/$D/adni/stage318/why/rule.txt" "$W/broken/$D/adni/stage318/why/rule.txt" || fail "the reports differ"
echo "the interrupted run's report equals the uninterrupted one's"
cd "$W/broken" && echo "made up: 012_S_3456" > $D/adni/stage318/why/logs/extra.log && bash $D/stage318/job_w318.sh 2>&1 | tail -n 1 | grep -q "WHY TEST FAILED: the outputs hold a subject ID (1 lines)" || fail "a subject ID was let through"
echo "a subject ID in a log is refused"
echo "MOCK PASSED"
