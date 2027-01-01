#!/bin/bash
# Stage 358: puts the code and its job script on the cluster, checks every input is there, and submits the ONE CPU job the user approved on 26 Dec 2026 ("Yes, one Run:ai CPU job",
# NOTES.md). Without "go" it stops before copying or submitting anything (a dry run). After submitting it starts the watcher, wait358.sh.
#   bash submit358.sh [go]
set -uo pipefail
S=$(cd "$(dirname "$0")" && pwd) HOST=aicheadnode REPO=/nfs/home/nglazman/crl-2/multiview-crl D=out/burden_feasibility_20261102
NAME=burden-s358 R=$REPO/$D
remote() { ssh -o BatchMode=yes -o ConnectTimeout=20 "$HOST" "$@"; }
die() { echo "STOPPED: $*"; exit 1; }
of() { sha256sum "$1" | cut -c1-12; }
[ "$(of "$S/lists358.py")" = "$(grep -o 'lists358.py:[0-9a-f]*' "$S/job_lists.sh" | cut -d: -f2)" ] || die "job_lists.sh names another lists358.py"
[ "$(of "$S/../stage342/depth342.py")" = "$(grep -o 'depth342.py:[0-9a-f]*' "$S/job_lists.sh" | cut -d: -f2)" ] || die "job_lists.sh names another depth342.py"
grep -qxF "MOCK JOB 358 PASSES: lists358.py $(of "$S/lists358.py"), job_lists.sh $(of "$S/job_lists.sh")" "$S/checks.txt" || die "checks.txt has no passed mock job for these two files"
files=$(sed -n 's/^for pair in //; /stage[0-9]*\/.*:[0-9a-f]\{12\}/p' "$S/job_lists.sh" | grep -oE '(stage|adni/)[^ :]*:[0-9a-f]{12}' | grep -v '^stage358/' | sed 's/${E}/adni_n4_96_codebatch_predict0_c512_20k_j3_aeenc_scanonly/')
have=$(remote "cd $R && while IFS=: read -r f want; do [ \"\$(sha256sum \"\$f\" 2> /dev/null | cut -c1-12)\" = \"\$want\" ] && echo ok || echo \"wrong \$f\"; done
    for s in train val test; do for x in t1 flair ids; do [ -s adni/bank_n4_96/\${s}_\$x.npy ] && echo ok || echo \"wrong adni/bank_n4_96/\${s}_\$x.npy\"; done; done" <<< "$files")
want=$(($(wc -l <<< "$files") + 9))
[ "$(grep -c '^ok$' <<< "$have")" = "$want" ] || die "$(grep '^wrong' <<< "$have" | head -5)"
echo "all $want inputs and shared scripts on the cluster are the named ones"
there=$(remote "ls -d $R/adni/logs/stage358*.log $R/adni/stage358 $R/stage358 2> /dev/null")
[ -z "$there" ] || die "stage 358 is already on the cluster: $there"
jobs=$(remote "runai training standard list --project nglazman 2>&1") || die "runai does not answer: $(tail -n 1 <<< "$jobs")"
grep -qiE 'authentication failed|token has expired|runai login' <<< "$jobs" && die "runai is not logged in"
case "$jobs" in *"$NAME"*) die "$NAME is already listed" ;; esac
cmd="cd $REPO && bash $D/stage358/job_lists.sh >> $D/adni/logs/stage358.log 2>&1"
submit="runai training standard submit $NAME --project nglazman --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm \
--exclude-node h1 --exclude-node h2 --exclude-node h3 --cpu-core-request 16 --cpu-core-limit 32 --cpu-memory-request 64G --cpu-memory-limit 128G \
--backoff-limit 50 --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"$cmd\""
if [ "${1:-}" != go ]; then echo "DRY RUN, nothing copied or submitted. Would run:"; echo "$submit"; exit 0; fi
remote "mkdir -p $R/stage358 $R/adni/logs" && scp -q -o BatchMode=yes "$S/lists358.py" "$S/job_lists.sh" "$S/../stage342/depth342.py" "$HOST:$R/stage358/" || die "copy failed"
[ "$(remote "cd $R/stage358 && sha256sum lists358.py job_lists.sh depth342.py" | cut -c1-12 | tr '\n' ' ')" = "$(of "$S/lists358.py") $(of "$S/job_lists.sh") $(of "$S/../stage342/depth342.py") " ] || die "the copies differ"
remote "$submit" && echo "$(date '+%F %T') submitted $NAME" || die "runai refused"
setsid nohup bash -c "$(cat "$S/wait358.sh")" > "$S/wait.log" 2>&1 < /dev/null &
echo $! > "$S/wait.pid"
