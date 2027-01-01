#!/bin/bash
# Stage 424 (rules: RULES.md, frozen): sends the approved jobs, each once.
#   DRY=1 bash go424.sh     every check, nothing copied or sent
#   bash go424.sh           goes on in the background (log: wait.log): tuning runs E, H (and F if the file APPROVED_F is here), the two choices, the final runs of the new set-ups that were chosen, the reading job
# Nothing is sent unless the file APPROVED is here (Natalia's words). Before the final runs it adds up the seconds of graphics card used and the estimate for the final runs from the tuning runs' own step times;
# if the sum would pass the rules' limit (29 GPU hours, 40 with F) it sends nothing more, says what it would need, and stops. It never sends a name that is in submitted.txt. Run again after a stop, it
# goes on with what was not sent yet. Group results come back to back/. At most 3 tuning and 6 final runs.
set -uo pipefail
(($# == 0)) || { echo "no arguments: put DRY=1 in front for a dry run"; exit 1; }
S=${S424_HERE:-/home/ng24/projects/multiview-crl/out/burden_feasibility_20261102/causal/stage424}
if [ -z "${DRY:-}" ] && ! [ -s "$S/APPROVED" ]; then echo "REFUSED: there is no file APPROVED in $S"; exit 1; fi
if [ -z "${DRY:-}" ] && [ -z "${INSIDE:-}" ]; then  # a copy in memory, so that a change to this file cannot disturb it
    INSIDE=1 setsid nohup bash -c "$(cat "$S/go424.sh")" go424.sh >> "$S/wait.log" 2>&1 < /dev/null &
    sleep 45; tail -n 12 "$S/wait.log"; echo "it goes on in the background; log: $S/wait.log"; exit 0
fi
cd "$S" || exit 1
source "${S424_RESOURCES:-../stage368/resources.sh}"
say() { echo "$(date '+%F %H:%M:%S') $*"; }
halt() { say "STOPS: $*"; exit 1; }
exec 9> watcher.lock; flock -n 9 || halt "another one is running"
[ -s frozen.sha256 ] && sha256sum -c frozen.sha256 > /dev/null || halt "the rules are not frozen, or changed"
[ -s tested.sha256 ] && sha256sum -c tested.sha256 > /dev/null || halt "a file changed after the rehearsal"
grep -q "^CHECK COPY 424 PASSES" check_copy424.txt || halt "gate G1: the trainer is not checked with the autoencoder's flags"
FILES="RULES.md saved424.txt tune424.py read424.py job_train424.sh job_cpu424.sh job_read424.sh"
ARMS="E H" CAP=29 WITH_F=""
if [ -s APPROVED_F ]; then ARMS="E H F" CAP=40 WITH_F=F; fi
CAP=$((CAP * 3600))
touch submitted.txt; mkdir -p back
end_of() { remote "tail -n 1 $R/adni/logs/$1 2> /dev/null" | tr -d '\000' | cut -c1-300; }
send() { # NAME LOG RESOURCES SCRIPT...
    local name=$1 log=$2 needs=$3 jobs out cmd there; shift 3
    grep -qxF "$name" submitted.txt && return 0
    [[ $name != *-tune-* ]] || [ "$(grep -c -- '-tune-' submitted.txt)" -lt 3 ] || halt "the three tuning runs are used up"
    [[ $name != *-final-* ]] || [ "$(grep -c -- '-final-' submitted.txt)" -lt 6 ] || halt "the six final runs are used up"
    jobs=$(remote "runai training standard list --project nglazman 2>&1") && grep -q Workload <<< "$jobs" || halt "Run:ai does not answer (login expired?), $name is not sent: $(tail -n 1 <<< "$jobs" | cut -c1-160)"
    grep -q "$name " <<< "$jobs" && halt "$name exists on the cluster but is not in submitted.txt"
    there=$(remote "test -e $R/adni/logs/$log && echo there || echo none"); [ "$there" = none ] || halt "$log exists, or the cluster does not answer"
    cmd="runai training standard submit $name --project nglazman --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm $needs --backoff-limit 50 --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"cd $REPO && bash $D/stage424/$* >> $D/adni/logs/$log 2>&1\""
    [ -n "${DRY:-}" ] && { say "DRY, would send: $cmd"; return 0; }
    echo "$name" >> submitted.txt
    out=$(remote "$cmd" 2>&1) || halt "Run:ai refused $name: $(tail -n 1 <<< "$out" | cut -c1-200)"
    say "sent $name"
}
ended() { # LOG HOURS: waits for the job's own last line
    [ -n "${DRY:-}" ] && return 0
    local n last
    for ((n = 0; n < $2 * 60; n++)); do
        last=$(end_of "$1")
        case "$last" in *"JOB DONE"*) say "$last"; return 0 ;; *"JOB FAILED"*) say "$last"; return 1 ;; esac
        sleep "${S424_WAIT:-60}"
    done
    say "$1: no end after $2 hours"; return 1
}
fetch() { # FILES under adni, group results only
    local f n
    [ -n "${DRY:-}" ] && return 0
    for f in "$@"; do
        n=$(remote "test -s $R/adni/$f && grep -a -c -E '[0-9]{3}_S_[0-9]{3,5}' $R/adni/$f")
        [ "$n" = 0 ] && scp -q -o BatchMode=yes "$HOST:$R/adni/$f" "back/$(basename "$f")" || say "not brought back: $f (${n:-missing})"
    done
}
hours() { awk -v s="$1" 'BEGIN {printf "%.1f", s / 3600}'; }
if ! grep -q . submitted.txt; then
    [ "$(remote "test -e $R/stage424 -o -e $R/adni/stage424 && echo there || echo none")" = none ] || halt "the cluster has a stage 424 already, or does not answer"
    # every file the job scripts name by checksum, but this stage's own; and every saved file
    list=$( { grep -ohE '(stage[0-9a-z/_]+|adni/[0-9a-z/_]+)\.[a-z]+:[0-9a-f]{12}' job_train424.sh job_cpu424.sh | grep -v '^stage424/' | sed "s#^#$D/#; s#:# #"
        grep '^check ' job_read424.sh | grep -v 'check \$H/' | sed "s#\$A#$D/adni#; s#\$D#$D#; s#^check ##"
        sed "s#^#$D/adni/#" saved424.txt; } | sort -u)
    bad=$(ssh -o BatchMode=yes -o ConnectTimeout=20 "$HOST" "cd $REPO; while read -r f h; do [ \"\$(sha256sum \$f 2> /dev/null | cut -c1-12)\" = \$h ] || echo \$f; done; echo checked" <<< "$list") || halt "the cluster does not answer"
    [ "$bad" = checked ] || halt "not the checked files on the cluster: $(echo $bad | cut -c1-300)"
    say "$(wc -l <<< "$list") files on the cluster are the checked ones, $(grep -c . saved424.txt) of them saved results of stages 333, 353, 384 and 404"
    need="stage353/s353_tune/train_ids.npy stage353/s353_tune/val_t1.npy stage353/s353_tune/test_flair.npy bank_n4_96/train_t1.npy bank_n4_96/train_flair.npy"
    bad=$(remote "cd $R/adni && for f in $need; do test -s \$f || echo \$f; done; echo checked") || halt "the cluster does not answer"
    [ "$bad" = checked ] || halt "missing on the cluster: $(echo $bad | cut -c1-300)"
    [ "$(remote "python3 -c \"import json; print(json.load(open('$R/adni/stage353/s353_tune/bank_meta.json'))['parts'])\"")" = "{'train': 941, 'val': 120, 'test': 60}" ] || halt "the tuning scans are not stage 353's 941 + 120 + 60"
    free=$(remote "df -BG --output=avail $R/adni | tail -n 1" | tr -dc 0-9); [ "${free:-0}" -ge 300 ] || halt "only ${free:-?} GB free"
    if [ -z "${DRY:-}" ]; then
        remote "mkdir $R/stage424 $R/adni/stage424" || halt "no folder on the cluster"
        for f in $FILES; do
            scp -q -o BatchMode=yes "$f" "$HOST:$R/stage424/$f" && [ "$(remote "sha256sum $R/stage424/$f" | cut -c1-64)" = "$(sha256sum "$f" | cut -c1-64)" ] || halt "$f was not copied whole"
        done
        say "files copied and checked"
    fi
fi
# round 1; each run has a limit of its own, all three together 15 hours
declare -A LIMIT=([E]=14400 [H]=14400 [F]=25200)
for x in $ARMS; do send burden-s424-tune-${x,,} stage424_tune_${x,,}.log "$GPU" job_train424.sh tune $x 42 ${LIMIT[$x]}; done
bad=""; for x in $ARMS; do ended stage424_tune_${x,,}.log 48 || bad="$bad $x"; done
for x in $ARMS; do fetch logs/stage424_tune_${x,,}.log; done
[ -z "$bad" ] || halt "tuning runs$bad; nothing is chosen"
send burden-s424-choose stage424_choose.log "$CPU" job_cpu424.sh $WITH_F
ended stage424_choose.log 12 || { fetch logs/stage424_choose.log; halt "the choice"; }
fetch logs/stage424_choose.log stage424/choice.json stage424/CHOICE_contrastive stage424/CHOICE_autoencoder $(for x in $ARMS; do [ -e back/stage424_tune_${x,,}.log ] && grep -q 'does not fit the card' back/stage424_tune_${x,,}.log || echo stage424/curves/tune_$x.json; done)
if [ -n "${DRY:-}" ]; then con=${WITH_F:-E} auto=H; say "DRY: as if $con and H were chosen, the most that could be sent"; else con=$(tr -dc DEF < back/CHOICE_contrastive | cut -c1) auto=$(tr -dc CH < back/CHOICE_autoencoder | cut -c1); fi
[ -n "$con" ] && [ -n "$auto" ] || halt "no choice came back"
say "chosen: contrastive $con, autoencoder $auto"
# round 2
FINAL=""; [ "$con" = D ] || FINAL=$con; [ "$auto" = C ] || FINAL="$FINAL H"
if [ -n "${DRY:-}" ]; then
    for x in $FINAL; do for s in 42 1 2; do send burden-s424-final-${x,,}-s$s stage424_final_${x,,}_s$s.log "$GPU" job_train424.sh final $x $s SECONDS_FROM_THE_BUDGET; done; done
elif [ -n "$FINAL" ]; then
    if ! [ -s limits.txt ]; then # the budget: used so far, and what the final runs need by the tuning runs' own step times, with 10 minutes a run for the start, the evaluations and the export
        used=$(remote "cat $R/adni/stage424/seconds_tune_*" | awk '{s += $1} END {print s + 0}'); [ "$used" -gt 0 ] || halt "the seconds used are not known"
        total=0; echo -n > limits.part
        for x in $FINAL; do
            t=$(remote "cat $R/adni/stage424/steptime_tune_$x"); [[ $t =~ ^[0-9]+\.[0-9]+$ ]] || halt "the step time of $x is not known"
            n=20000; [ $x = H ] && n=40000
            one=$(awk -v t="$t" -v n=$n 'BEGIN {printf "%d", t * n + 600}'); total=$((total + 3 * one)); echo "$x $one" >> limits.part
            say "set-up $x: $t s a step, about $(hours $one) GPU hours a final run, three runs"
        done
        say "GPU hours: used $(hours $used), needed for the final runs about $(hours $total), together $(hours $((used + total))); the rules' limit is $(hours $CAP)"
        [ $((used + total)) -le $CAP ] || halt "OVER THE LIMIT: the final runs of set-up(s) $FINAL need about $(hours $total) GPU hours, $(hours $((CAP - used))) are left of $(hours $CAP). No final run and no reading is sent; ask Natalia"
        awk -v u=$used -v c=$CAP -v t=$total '{l = $2 * (c - u) / t; m = 1.5 * $2; printf "%s %d\n", $1, (l < m ? l : m)}' limits.part > limits.txt; rm -f limits.part # what is left is shared out, so all runs together stay within the limit
    fi
    for x in $FINAL; do for s in 42 1 2; do send burden-s424-final-${x,,}-s$s stage424_final_${x,,}_s$s.log "$GPU" job_train424.sh final $x $s $(awk -v x=$x '$1 == x {print $2}' limits.txt); done; done
    bad=""; for x in $FINAL; do for s in 42 1 2; do ended stage424_final_${x,,}_s$s.log 48 || bad="$bad $x-s$s"; done; done
    for x in $FINAL; do for s in 42 1 2; do fetch logs/stage424_final_${x,,}_s$s.log stage424/curves/final_${x}_s$s.json; done; done
    [ -z "$bad" ] || halt "final runs$bad; nothing is read"
else
    say "no new set-up is chosen: no final run"
fi
send burden-s424-read stage424_read.log "$CPU" job_read424.sh
ended stage424_read.log 24 || { fetch logs/stage424_read.log stage424/gates.json; halt "the reading job"; }
fetch stage424/{result,join,gates}.json stage424/rule.txt logs/stage424_read.log
say "${DRY:+DRY RUN PASSES. }END"
