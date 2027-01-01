#!/bin/bash
# Stage 426: sends the short rehearsal (speed426.sh) once. Allowed inside the 11 GPU hours that Natalia approved on 29 Dec 2026, 07:57:43 GMT, once the tests on made-up scans pass.   [DRY=1] bash send_speed426.sh
set -uo pipefail
cd "$(dirname "$0")" || exit 1; source ../stage368/resources.sh
halt() { echo "STOPS: $*"; exit 1; }
sha256sum -c --quiet files.sha256 || halt "files.sha256"; sha256sum -c --quiet tested.sha256 || halt "tested.sha256"
grep -q "^G1 PASSES" trainer.log && grep -q "^MOCK 426 END" mock.log || halt "the tests have not passed"
[ -e speed_sent.txt ] && halt "it was sent before"
[ "$(remote "test -e $R/stage426_speed -o -e $R/adni/stage426_speed -o -e $R/adni/logs/stage426_speed.log && echo there || echo none" < /dev/null)" = none ] || halt "it is there already"
jobs=$(remote "runai training standard list --project nglazman 2>&1" < /dev/null); grep -q Workload <<< "$jobs" || halt "Run:ai does not answer"; grep -q "burden-s426-speed " <<< "$jobs" && halt "the name exists"
T=$(mktemp -d); mkdir $T/stage426_speed; cp -r --parents $(awk '{print $2}' files.sha256) speed426.sh $T/stage426_speed/
sed -i 's#stage426#stage426_speed#g' $T/stage426_speed/job_train426.sh; (cd $T/stage426_speed && sha256sum $(awk '{print $2}' "$OLDPWD/files.sha256") > files.sha256)
cmd="runai training standard submit burden-s426-speed --project nglazman --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm $GPU --backoff-limit 0 --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"cd $REPO && bash $D/stage426_speed/speed426.sh >> $D/adni/logs/stage426_speed.log 2>&1\""
[ -n "${DRY:-}" ] && { echo "DRY: $cmd"; grep -n stage426 $T/stage426_speed/job_train426.sh | cut -c1-160; exit 0; }
scp -q -r -o BatchMode=yes $T/stage426_speed "$HOST:$R/" < /dev/null || halt "not copied"
[ "$(remote "cd $R/stage426_speed && sha256sum -c --quiet files.sha256 && echo same" < /dev/null)" = same ] || halt "not copied whole"
date > speed_sent.txt; remote "$cmd" < /dev/null 2>&1 | tail -n 3
