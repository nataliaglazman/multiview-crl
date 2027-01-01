#!/bin/bash
# Stage 422 part B: when the usual contrastive run on the lined-up scans is done, sends stage 421's job for the small matches on that set, once, with what is left of the 26 hours; then the
# cross-reading; then, when the autoencoder is done too, the comparison without a graphics card and the recount. Edits nothing of stage 421's.   nohup bash go_small422.sh
set -uo pipefail
S=$(cd "$(dirname "$0")" && pwd); cd "$S" || exit 1
source ../stage368/resources.sh
PY=/home/ng24/miniconda3/envs/monai_env/bin/python TOTAL=93600 AUTO=43200 CROSS=1200
say() { echo "$(date '+%F %T') $*"; }
die() { say "WATCHER STOPS: $*"; exit 1; }
exec 9> watcher.lock; flock -n 9 || die "another watcher runs"
sha256sum -c --quiet frozen.sha256 || die "a frozen file changed"
ended() { # LOG
    local n last; for ((n = 0; n < 2880; n++)); do
        last=$(remote "tail -n 1 $R/adni/logs/$1 2> /dev/null" < /dev/null | tr -d '\000' | cut -c1-300)
        case "$last" in *"JOB DONE"*) say "$1: $last"; return 0 ;; *"JOB FAILED"*) say "$1: $last"; return 1 ;; esac; sleep 30; done
    say "$1: no end after 24 hours"; return 1
}
send() { # NAME LOG RESOURCES COMMAND
    local list waiting n out; grep -qxF "$1" submitted.txt 2> /dev/null && return 0
    for ((n = 0; n < 720; n++)); do
        list=$(remote "runai training standard list --project nglazman 2>&1" < /dev/null) && grep -q Workload <<< "$list" && {
            grep -q "$1 " <<< "$list" && die "$1 exists"
            waiting=$(grep Pending <<< "$list" | grep -oE 'burden-[a-z]*[0-9]+[a-z0-9-]*' | grep -v '^burden-s422' | tr '\n' ' '); [ -z "$waiting" ] && break; ((n % 15 == 0)) && say "waiting behind: $waiting"; }
        sleep 60; done
    [ "$n" -lt 720 ] || die "no room in 12 hours"
    [ "$(remote "test -e $R/adni/logs/$2 && echo there || echo none" < /dev/null)" = none ] || die "$2 exists or no answer"
    out=$(remote "runai training standard submit $1 --project nglazman --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm $3 --backoff-limit 50 --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"cd $REPO && $4 >> $D/adni/logs/$2 2>&1\"" 2>&1 < /dev/null) || die "refused $1: $(tail -n 1 <<< "$out" | cut -c1-200)"
    echo "$1" >> submitted.txt; say "sent $1"
}
used() { remote "cat $R/adni/stage422/seconds_$1" < /dev/null | grep -xE '[0-9]+'; }
fetch() { local n; n=$(remote "test -s $R/adni/$1 && grep -a -c -E '[0-9]{3}_S_[0-9]{3,5}' $R/adni/$1" < /dev/null); [ "$n" = 0 ] && scp -q -o BatchMode=yes "$HOST:$R/adni/$1" "back/${1##*/}" < /dev/null || say "not copied: $1 (${n:-missing})"; }
mkdir -p back
usual=1 auto=1 small=0
ended stage422_usual.log || usual=0
if [ $usual = 1 ]; then
    theirs=$(remote "cd $R/stage421 && sha256sum job_train421.sh whole421.py warm.py local421.py boxes421.npz NOTES.md | cut -c1-12 | tr '\n' ' '" < /dev/null)
    [ "$theirs" = "6b1db9b21a70 f14a84369798 24518f19c93e 9c544a9d9baa c991a818952a fd8f95569daa " ] || die "stage 421's files are not the ones passed on: $theirs"
    u=$(used usual) || die "no count of seconds"
    cap=$((TOTAL - u - AUTO - CROSS)); [ $cap -le 28000 ] || cap=28000
    say "usual contrastive took $u s; the small matches may take $cap s"
    send burden-s422-small stage422_small.log "$GPU" "S421_TAG=aligned S421_BANK=$D/adni/bank_n4_192_aligned S421_LIMIT=$cap bash $D/stage421/job_train421.sh 42"
    ended stage422_small.log && ended stage421_s42.log && { send burden-s422-cross stage422_cross.log "$GPU" "bash $D/stage422/job_cross422.sh"; ended stage422_cross.log && small=1; }
fi
ended stage422_auto.log || auto=0
for f in logs/stage422_{usual,auto,small,cross}.log stage422/curves/{usual,auto}.json stage422/repeat_{usual,auto}.json stage421aligned/curves/s42.json stage421aligned/repeat_s42.json; do fetch $f; done
[ $usual$auto = 11 ] || die "a network is missing"
if [ $small = 1 ]; then kinds='"u", "a", "n"'; ended stage421_compare.log || die "stage 421's comparison is not in: the small matches' spread is missing"; else kinds='"u", "a"'; say "the small matches are not in: the main test is the mean of two kinds (RULES.md)"; fi
echo "{\"kinds\": [$kinds]}" | ssh -o BatchMode=yes "$HOST" "mkdir -p $R/adni/stage422/read && cat > $R/adni/stage422/read/files.json" || die "files.json"
send burden-s422-compare stage422_compare.log "$CPU" "bash $D/stage422/job_score422.sh"
ended stage422_compare.log || die "the comparison"
for f in result.json rule.txt draws.npz bias.json bias.txt; do fetch stage422/read/$f; done
"$PY" recount422.py back/draws.npz back/result.json > back/recount.txt 2>&1 || die "the second program does not agree"
say "WATCHER DONE: $(head -n 1 back/rule.txt); $(tail -n 1 back/recount.txt)"
