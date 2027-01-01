#!/bin/bash
# go441.sh whole, with a made-up cluster (a local folder; ssh, scp and runai are stand-ins; nothing leaves this machine).   bash test_go441.sh WORK   (WORK: a new folder)
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); W=$1; [ ! -e "$W" ] || { echo "$W exists"; exit 1; }; mkdir -p "$W"; bad=0
RUNS="T_a_s42 T_a_s1 T_b_s42 T_b_s1 AE_a_s42 AE_a_s1 AE_b_s42 AE_b_s1"
make() {
    T=$W/$1; R=$T/nfs/out/burden_feasibility_20261102; A=$R/adni; mkdir -p "$T"/{bin,s} "$A/logs" "$A/stage438/exports"
    for f in go441.sh RULES.md RULES_ADD.md rules.sha256 mem441.py second441.py job441.sh fixed.txt; do cp "$HERE/$f" "$T/s/"; done
    (cd "$T/s" && sha256sum go441.sh mem441.py second441.py job441.sh fixed.txt > tested.sha256)
    sed "s#^HOST=aicheadnode REPO=[^ ]*#HOST=nowhere REPO=$T/nfs#" "$HERE/../stage368/resources.sh" > "$T/resources.sh"
    printf '#!/bin/bash\n[ -e %s/down ] && exit 255\nwhile [[ $1 = -* ]]; do shift 2; done; shift; exec bash -c "$*"\n' "$T" > "$T/bin/ssh"
    printf '#!/bin/bash\na=("$@"); cp "${a[-2]#nowhere:}" "${a[-1]#nowhere:}"\n' > "$T/bin/scp"
    cat > "$T/bin/runai" <<END
#!/bin/bash
[ -e $T/login ] && { echo "error: not logged in"; exit 1; }
[ "\$3" = list ] && { echo "Workload a"; cat $T/there 2> /dev/null; exit 0; }
echo x >> $T/asked; [ -e $T/refuse ] && { rm $T/refuse; echo "error: busy"; exit 1; }
[ -s $T/s/exports.txt ] || echo "sent before the checksums" >> $T/early
echo "\$4 Running" >> $T/there; o=$A/stage441; mkdir -p \$o; for f in memorise read recount rule; do echo '{}' > \$o/\$f.json; done; echo words > \$o/rule.txt
[ -e $T/id ] && echo 101_S_9001 >> \$o/rule.txt
if [ -e $T/fail ]; then echo "x JOB FAILED: made up" > $A/logs/stage441.log; else echo "x JOB DONE" > $A/logs/stage441.log; fi
[ -e $T/lost ] && { echo "error: connection reset"; exit 1; }; exit 0
END
    chmod +x "$T"/bin/*
}
log_of() { local x=${1,,}; echo "$A/logs/stage438_${x/_s/_}.log"; }
trained() { echo "code $1" > "$A/stage438/exports/$1.npz"; echo r > "$A/stage438/DONE_$1"; echo "now JOB DONE $1; inner layer saved" > "$(log_of $1)"; }
all() { for x in $RUNS; do trained $x; done; }
readjob() { echo "now JOB $1 reading" > "$A/logs/stage438_read.log"; }
go() { PATH=$T/bin:$PATH INSIDE=1 S441_HERE=$T/s S441_RESOURCES=$T/resources.sh S441_WAIT=.2 S441_TICK=.1 S441_LOOKS=${LOOKS:-8} S441_LONG=5 "$@" bash "$T/s/go441.sh" > "$T/said" 2>&1 < /dev/null; }
check() { # WORDS SENDS
    local n; n=$(cat "$T/asked" 2> /dev/null | wc -l); echo "  $(basename "$T"): $(tail -n 1 "$T/said" | cut -c21-200) ($n sends)"
    grep -qF -- "$1" "$T/said" && [ "$n" = "$2" ] && [ ! -e "$T/early" ] || { echo "NOT AS IT SHOULD BE"; cat "$T/said"; bad=1; }
}
make nothing_yet; go; check "has not ended" 0; go env DRY=1; check "would wait now" 0
make well; all; readjob DONE; go env DRY=1; check "would be sent now" 0; [ ! -e "$R/stage441" ] || { echo "the dry run copied"; bad=1; }; go; check "WATCHER DONE" 1; [ "$(ls "$T/s/out" | wc -l)" = 6 ] || bad=1; go; check "WATCHER DONE" 1
make still_reading; all; go; check "has not ended" 0; readjob FAILED; go; check "WATCHER DONE" 1
make seven; all; readjob DONE; rm "$A/stage438/DONE_AE_b_s1"; go; check "has not ended" 0
make open_log; all; readjob DONE; echo "step 5" > "$(log_of T_b_s1)"; go; check "has not ended" 0
make training_failed; all; readjob DONE; echo "x JOB FAILED hour limit" > "$(log_of AE_a_s42)"; go; check "training failed: AE_a_s42" 0
make comes_later; (sleep 1; all; readjob DONE) & LOOKS=60 go; wait; check "WATCHER DONE" 1
make cluster_down; all; readjob DONE; touch "$T/down"; (sleep 1; rm "$T/down") & LOOKS=60 go; wait; check "WATCHER DONE" 1
make no_login; all; readjob DONE; touch "$T/login"; (sleep 2; rm "$T/login") & go; wait; check "WATCHER DONE" 1
make refused_once; all; readjob DONE; touch "$T/refuse"; go; check "WATCHER DONE" 2
make answer_lost; all; readjob DONE; touch "$T/lost"; go; check "WATCHER DONE" 1
make job_fails; all; readjob DONE; touch "$T/fail"; go; check "not sent again" 1; go; check "not sent again" 1
make id_found; all; readjob DONE; touch "$T/id"; go; check "held a subject ID" 1; [ ! -e "$T/s/out/rule.txt" ] || bad=1
make strangers_job; all; readjob DONE; echo "burden-s441 Running" > "$T/there"; go; check "never sent it" 0
make folder_there; all; readjob DONE; mkdir "$R/stage441"; go; check "stage 441 already" 0
make changed; all; readjob DONE; echo "# x" >> "$T/s/mem441.py"; go; check "changed after the rehearsal" 0
make rules; all; readjob DONE; chmod u+w "$T/s/RULES.md"; echo x >> "$T/s/RULES.md"; go; check "the rules changed" 0
[ $bad = 0 ] && echo "TEST GO 441 PASSES" || echo "TEST GO 441 FAILS"
