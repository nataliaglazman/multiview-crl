#!/bin/bash
# Stage 488 on the lab PC (RULES.md, "People's files"): one test, copies in memory only, deleted at the end.
#   bash pc488.sh cluster   reads only: the older stages' frozen lists and every file they checked, on the cluster -> on_cluster.txt (names of files, no people)
#   bash pc488.sh copy      the files of files.txt into the private folder, each compared with the cluster's checksum
#   bash pc488.sh run       the job, with the frozen programs of this folder
#   bash pc488.sh keep      group numbers and logs -> back/, if they hold no subject ID
#   bash pc488.sh wipe      deletes the private folder
set -uo pipefail
S=$(cd "$(dirname "$0")" && pwd); cd "$S" || exit 1
source /home/ng24/projects/multiview-crl/out/burden_feasibility_20261102/causal/stage368/resources.sh
W=${W488:-/dev/shm/stage488_private} C=$W/checkout O=$D/adni/stage488 IDS='[0-9]{3}_S_[0-9]{3,5}'
umask 077; ulimit -c 0
die() { echo "STOP: $*"; exit 1; }
case "${1:-}" in
cluster)
    remote "cd $REPO && D=$D && bash -s" > on_cluster.tmp <<'END' || die "$(tail -n 2 on_cluster.tmp)"
A=$D/adni
D=${D:-out/burden_feasibility_20261102}; A=$D/adni
for s in stage433/frozen.sha256 stage434/frozen.sha256 stage418u/frozen_u.sha256; do (cd $D/${s%/*} && sha256sum -c --quiet ${s#*/}) || { echo "BAD $s"; exit 1; }; done
one() { [ "$(sha256sum "$1" 2> /dev/null | cut -c1-12)" = "$2" ] && echo "$1 $2" || echo "BAD $1"; }
export -f one
for job in $D/stage433/job433.sh $D/stage434/job434.sh; do grep -E '^check [$e]' $job | while read -r _ file sum; do file=${file//'$A'/$A}; file=${file//'$D'/$D}; echo "$file $sum"; done; done | sort -u | xargs -P 6 -L 1 bash -c 'one "$0" "$1"'
END
    grep -q '^BAD' on_cluster.tmp && die "$(grep -m 3 '^BAD' on_cluster.tmp)"
    sort -u on_cluster.tmp > on_cluster.txt; rm on_cluster.tmp; echo "right on the cluster: $(wc -l < on_cluster.txt) files";;
copy)
    [ ! -e "$W" ] || die "$W exists"
    [ -s files.txt ] || die "no files.txt"
    mkdir -m 700 "$W" && mkdir "$C" "$W/tmp" || die "no private folder"
    remote "cd $REPO && tar -chf - --files-from=-" < files.txt | tar -xf - -C "$C" || die "not copied whole"
    remote "cd $REPO && xargs -d '\n' -P 6 -n 40 sha256sum" < files.txt | sort -k 2 > "$W/theirs"
    (cd "$C" && xargs -d '\n' -P 6 -n 40 sha256sum < "$S/files.txt") | sort -k 2 > "$W/mine"
    cmp "$W/theirs" "$W/mine" && [ "$(wc -l < "$W/mine")" = "$(wc -l < files.txt)" ] || die "a copy differs from the cluster's file"
    echo "copied and compared: $(wc -l < files.txt) files, $(du -sh "$C" | cut -f1), folder $(stat -c '%A %U' "$W")";;
run)
    [ -d "$C" ] || die "nothing copied"
    sha256sum -c --quiet frozen.sha256 || die "a frozen file changed"
    for f in RULES.md job488.sh pc488.sh files.txt on_cluster.txt known482/result.json known482/brain_result.json; do grep -q " $f$" frozen.sha256 || die "$f is not frozen"; done
    mkdir -p "$C/$D/stage488" "$C/$O"; cp --parents $(awk '{print $2}' frozen.sha256) frozen.sha256 "$C/$D/stage488/"; cp on_cluster.txt "$C/$O/"
    cd "$C" || exit 1
    [ -n "${REHEARSAL:-}" ] || unset S409_TRAIN S433_ANY S434_ANY
    export PATH=/data/natalia/stage418_trial/bin:$PATH TMPDIR=$W/tmp JOBLIB_TEMP_FOLDER=$W/tmp S488_JOBS=${S488_JOBS:-7}
    nice -n 10 bash "$D/stage488/job488.sh" 2>&1 | tee "$W/job.log" | cut -c1-260;;
keep)
    B=${B488:-$S/back}; mkdir -p "$B/again" "$B/brain" "$B/logs"
    cd "$C/$O" || exit 1
    n=$(cat *.json *.txt again/*.json brain/*.json brain/*.txt logs/*.log "$W/job.log" 2> /dev/null | grep -a -c -E "$IDS"); [ "$n" = 0 ] || die "$n lines hold a subject ID, nothing kept"
    python3 - *.json again/*.json brain/*.json <<'END' || die "a list as long as a group of people, nothing kept"
import json, sys
SIZES = {1129, 1552, 818, 831, 607, 593, 430, 311, 272, 238, 177, 175, 156, 137, 130, 219, 287, 510, 982, 1121}
def walk(x, at):
    if isinstance(x, (list, dict)):
        if len(x) in SIZES: sys.exit(f"{at}: {len(x)} entries")
        for k, v in (x.items() if isinstance(x, dict) else enumerate(x)): walk(v, f"{at}/{k}")
for f in sys.argv[1:]: walk(json.load(open(f)), f)
END
    cp *.json answer.txt result.txt "$B/"; cp again/*.json "$B/again/"; cp brain/*.json brain/*.txt "$B/brain/"; cp logs/*.log "$B/logs/"; cp "$W/job.log" "$B/"
    echo "kept: $(find "$B" -type f | wc -l) files, $(du -sh "$B" | cut -f1), no subject ID";;
wipe)
    case "$W" in /dev/shm/stage488_private*) ;; *) die "not the private folder";; esac
    rm -rf -- "$W"; [ ! -e "$W" ] && echo "deleted: $W";;
*) die "cluster, copy, run, keep or wipe";;
esac
