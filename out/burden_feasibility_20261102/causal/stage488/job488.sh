#!/bin/bash
# Stage 488 (rules: RULES.md) on the lab PC: stage 482's job with three one-copy networks. A checked file that was not copied must be on the list of files whose checksum was right on the cluster ($O/on_cluster.txt).
# Two chains at once: stage 433's program with the new networks, and stage 434's. Files with one row a person stay in adni/stage488, in memory. Always exits 0; the last line says how it ended. A second start keeps what is done.
set -uo pipefail
cd "$(dirname "$0")/../../.." || exit 0
D=out/burden_feasibility_20261102; A=$D/adni O=$D/adni/stage488 S=$D/stage488 J=${S488_JOBS:-7} WEIGHTS=${S488_WEIGHTS:-/data/natalia/stage486/aligned_42.pt}
stop() { echo "$(date '+%F %T') JOB FAILED: $*"; exit 0; }
(cd "$S" && sha256sum -c --quiet frozen.sha256) || stop "a frozen file changed"
(cd "$D/stage433" && sha256sum -c --quiet frozen.sha256) || stop "stage 433's programs changed"
(cd "$D/stage434" && sha256sum -c --quiet frozen.sha256) || stop "stage 434's programs changed"
(cd "$D/stage418u" && sha256sum -c --quiet frozen_u.sha256) || stop "a file of stage 418 changed"
n=0 left=0
for job in "$D/stage433/job433.sh" "$D/stage434/job434.sh"; do # every file that the two stages checked
    while read -r _ file sum; do
        file=${file//'$A'/$A}; file=${file//'$D'/$D}
        if [ ! -e "$file" ] && grep -qxF "$file $sum" "$O/on_cluster.txt"; then left=$((left + 1)); continue; fi
        [ "$(sha256sum "$file" 2> /dev/null | cut -c1-12)" = "$sum" ] || stop "$file is not the checked $sum"
        n=$((n + 1))
    done < <(grep -E '^check [$e]' "$job")
done
mkdir -p "$O/logs" "$O/brain/local"
export CUDA_VISIBLE_DEVICES= PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore PYTHONDONTWRITEBYTECODE=1 MALLOC_MMAP_MAX_=0 MALLOC_TRIM_THRESHOLD_=100000000000 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
H=$D/stage433; eval "P433=\"$(sed -n 's/^export PYTHONPATH=//p' "$D/stage433/job433.sh")\""; eval "P434=\"$(sed -n 's/^export PYTHONPATH=//p' "$D/stage434/job434.sh")\""
[ -n "$P433" ] && [ -n "$P434" ] || stop "the two stages' folders are not read"
echo "$(date '+%F %T') START stage 488 on $(hostname); rules sha256 $(sha256sum "$S/RULES.md" | cut -c1-12); $n checked files as they were, $left more checked on the cluster and not copied"
sed -n "/^python - <<'END'/,/^END\$/p" "$D/stage433/job433.sh" | sed '1d;$d' > "$O/logs/modules.py"
PYTHONPATH=$S:$P433 python "$O/logs/modules.py" > "$O/logs/modules.log" 2>&1 || stop "a module comes from another place: $(tail -n 1 "$O/logs/modules.log" | cut -c1-200)"
step() { # FOLDERS NAME PROGRAM ARGS...
    local name=$2 log=$O/logs/$2.log
    [ -e "$O/logs/$name.done" ] && return 0
    PYTHONPATH=$S:$1 python "$S/$3" "${@:4}" > "$log" 2>&1 || { echo "$(date '+%F %T') $name FAILED: $(tail -n 1 "$log" | cut -c1-300)"; return 1; }
    touch "$O/logs/$name.done"; echo "$(date '+%F %T') $name: $(tail -n 1 "$log" | cut -c1-200)"
}
first() {
    local w
    for w in codes graph nodes reads links control; do step "$P433" "$w" graph488.py "$w" "$O" --adni "$A" --jobs "$J" || return 1; done
    step "$P433" answers recount488.py answers "$O" --adni "$A" --weights "$WEIGHTS" || return 1
    step "$P433" again_codes recount488.py codes "$O" --adni "$A" || return 1
    step "$P433" again_links recount488.py links "$O" --adni "$A" & local p=$!
    for w in s42 n42 c42 e42; do step "$P433" "again_graph_$w" recount488.py graph "$O" --adni "$A" --name $w & p="$p $!"; done
    step "$P433" result graph488.py result "$O" --adni "$A" & p="$p $!"
    for w in $p; do wait "$w" || return 1; done
    step "$P433" compare recount488.py compare "$O" --adni "$A" || return 1
    step "$P433" again_nodes recount488.py nodes "$O" --adni "$A" --jobs "$J"
}
second() {
    local w
    for w in codes known real control result; do step "$P434" "brain_$w" brain488.py "$w" "$O/brain" --adni "$A" --jobs "$J" || return 1; done
    step "$P434" brain_again recount434.py "$O/brain" --adni "$A" --jobs "$J"
}
first & a=$!; second & b=$!
wait $a; x=$?; wait $b; y=$?
[ $x = 0 ] && [ $y = 0 ] || stop "a piece failed"
step "$P433" before recount488.py before "$O" --adni "$A" --known "$S/known482" || stop "g against stage 482"
step "$P433" answer answer488.py "$O" || stop "the answer"
n=$(cat "$O"/*.json "$O"/*.txt "$O"/again/*.json "$O"/brain/*.json "$O"/brain/*.txt "$O"/logs/*.log 2> /dev/null | grep -a -c -E '[0-9]{3}_S_[0-9]{3,5}' || true)
[ "$n" = 0 ] || stop "the outputs hold a subject ID ($n lines)"
echo "$(date '+%F %T') $(head -n 1 "$O/answer.txt")"
echo "$(date '+%F %T') JOB DONE"
