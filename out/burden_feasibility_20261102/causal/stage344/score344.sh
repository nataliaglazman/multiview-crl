#!/bin/bash
# Stage 344, the scoring: copies the checked code to the cluster, waits for the three training jobs, submits ONE CPU job (burden-s344-score, covered by the user's OK of
# 26 December, NOTES.md), waits for it, copies the group results back (each checked for subject IDs) and shows the rules. It can be started again; nothing is submitted twice.
#   setsid nohup bash -c "$(cat score344.sh)" > wait.log 2>&1 < /dev/null &          DRY=1: the checks only
set -uo pipefail
cd /home/ng24/projects/multiview-crl/out/burden_feasibility_20261102/causal/stage344 || exit 1
HOST=aicheadnode REPO=/nfs/home/nglazman/crl-2/multiview-crl D=out/burden_feasibility_20261102
R=$REPO/$D POLL=${S344_POLL:-60}
remote() { ssh -o BatchMode=yes -o ConnectTimeout=20 "$HOST" "$@"; }
say() { echo "$(date '+%F %H:%M:%S') $*"; }
refuse() { say "REFUSED: $*"; exit 1; }
sha() { sha256sum "$1" | cut -c1-12; }
grep -q '^TRIAL DONE' trial344.log && [ fair344.py -ot trial344.log ] && [ recount344.py -ot trial344.log ] || refuse "the scoring code has no passed trial"
for f in fair344.py recount344.py; do grep -q "^check .D/stage344/$f $(sha $f)$" job_score344.sh || refuse "the job names another $f"; done
bash -n job_score344.sh || refuse "job_score344.sh does not parse"
say "checks passed"
[ "${DRY:-0}" = 1 ] && exit 0
for f in fair344.py recount344.py job_score344.sh; do
    remote "mkdir -p $R/stage344 && cat > $R/stage344/$f" < "$f"
    [ "$(remote "sha256sum $R/stage344/$f" < /dev/null | cut -c1-12)" = "$(sha $f)" ] || refuse "$f was not copied whole"
done
old=
while true; do
    now=$(remote "cd $R/adni; for s in 42 1 2; do echo \"s\$s \$(grep -aE '^step +[0-9]+ global' logs/adni_n4_96_codebatch_predict0_c512_20k_j1p5_aerecon_scanonly_s\$s.log 2> /dev/null | tail -n 1 | awk '{print int(\$2 / 2000) * 2000}') \$(tail -n 1 logs/stage344_s\$s.log 2> /dev/null | cut -c1-160);\"; done" < /dev/null) || { sleep "$POLL"; continue; }
    if [ "$now" != "$old" ]; then say $now; old=$now; fi
    grep -q 'JOB FAILED' <<< "$now" && { say "a training job failed; nothing is scored"; exit 1; }
    [ "$(grep -c 'JOB DONE' <<< "$now")" = 3 ] && break
    sleep "$POLL"
done
if remote "runai training standard list --project nglazman" < /dev/null | grep -q burden-s344-score; then
    say "burden-s344-score exists already"
else
    remote "runai training standard submit burden-s344-score --project nglazman --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm \
        --exclude-node h1 --exclude-node h2 --exclude-node h3 --backoff-limit 20 --cpu-core-request 16 --cpu-core-limit 32 --cpu-memory-request 64G --cpu-memory-limit 128G \
        --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"cd $REPO && bash $D/stage344/job_score344.sh >> $D/adni/logs/stage344_score.log 2>&1\"" < /dev/null || refuse "the scoring job was not accepted"
    say "submitted burden-s344-score"
fi
old=
while true; do
    now=$(remote "cd $R/adni; echo \"parts \$(ls stage344/parts 2> /dev/null | grep -c npz) of 158; \$(tail -n 1 logs/stage344_score.log 2> /dev/null | cut -c1-200)\"" < /dev/null) || { sleep "$POLL"; continue; }
    if [ "$now" != "$old" ]; then say "$now"; old=$now; fi
    case "$now" in *"FAIR PAIR DONE"*) break ;; *"FAIR PAIR FAILED"*) exit 1 ;; esac
    sleep "$POLL"
done
mkdir -p out/logs
for f in $(remote "cd $R/adni && ls stage344/result.json stage344/rule.txt stage344/logs/join.log stage344/logs/recount.log stage344/curves/*.json logs/stage344_*.log logs/adni_n4_96_*_j1p5_aerecon_*.log" < /dev/null); do
    n=$(remote "grep -a -c -E '[0-9]{3}_S_[0-9]{3,5}' $R/adni/$f" < /dev/null)
    case "$f" in *.log) to=out/logs/ ;; *) to=out/ ;; esac
    if [ "$n" = 0 ]; then scp -q -o BatchMode=yes "$HOST:$R/adni/$f" "$to"; else say "not copied (looks like a subject ID on $n lines): $f"; fi
done
say "copied back"
cat out/rule.txt out/logs/recount.log
