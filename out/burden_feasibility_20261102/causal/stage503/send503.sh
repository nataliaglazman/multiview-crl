#!/bin/bash
# Stage 503: copies the files, waits until the cluster's job service has just opened (it opens and shuts since 31 Dec), sends the one job once and looks whether it gets a pod. No second try.
set -uo pipefail
S=$(cd "$(dirname "$0")" && pwd); cd "$S" || exit 1
source /home/ng24/projects/multiview-crl/out/burden_feasibility_20261102/causal/stage368/resources.sh
say() { echo "$(date '+%F %H:%M:%S') $*"; }
NAME=burden-s503-blend-s42 LOG=stage503.log
exec 9> lock_send; flock -n 9 || { say "another sender holds the lock"; exit 1; }
[ ! -s submitted.txt ] || { say "sent already: $(tr '\n' ' ' < submitted.txt)"; exit 1; }
sha256sum -c --quiet frozen.sha256 || { say "a frozen file changed"; exit 1; }
remote "cd $R && ls -d stage503 adni/stage503 2> /dev/null; for f in stage418p9/frozen_p9 stage481/frozen stage476/frozen stage418u/frozen_u; do (cd \${f%/*} && sha256sum -c --quiet \${f##*/}.sha256) || echo changed: \$f; done; ls adni/stage418p/targets_local.npz.sha256 adni/stage481/local/trips/detail_4.npz adni/stage481/local/count_shared.npz adni/stage418five/style_run/parts/style_i42.npz adni/stage418p/exports/adni_n4_96_codebatch_predict0_aimlocal418_small256w0_itsmove_c512_20k_j1p5_aeenc_scanonly_s42_step02500.npz > /dev/null || echo missing" < /dev/null > there.txt 2>&1
[ ! -s there.txt ] || { say "not as expected on the cluster: $(head -n 3 there.txt | tr '\n' ' ' | cut -c1-300)"; exit 1; }
remote "mkdir $R/stage503 $R/adni/stage503" < /dev/null && scp -q -o BatchMode=yes $(awk '{print $2}' frozen.sha256) frozen.sha256 "$HOST:$R/stage503/" < /dev/null && remote "cd $R/stage503 && sha256sum -c --quiet frozen.sha256" < /dev/null || { say "the files were not copied whole"; exit 1; }
say "files copied and checked"
look() { [ "$(timeout 20 ssh -o BatchMode=yes -o ConnectTimeout=10 aicheadnode 'timeout 3 bash -c "exec 3<>/dev/tcp/10.102.5.216/443" 2> /dev/null && echo open || echo shut' < /dev/null)" = open ]; }
shut=0 open=0; end=$(($(date +%s) + 3600))
while :; do   # the start of an opening, or a service that has stayed open for four minutes
    if look; then open=$((open + 1)); [ $shut -ge 2 ] || [ $open -ge 60 ] && break; else shut=$((shut + 1)) open=0; fi
    [ "$(date +%s)" -lt $end ] || { say "no opening in an hour: nothing sent"; exit 1; }
    sleep 3
done
say "the service is open"
jobs=$(remote "runai training standard list --project nglazman 2>&1" < /dev/null); grep -q "$NAME " <<< "$jobs" && { say "$NAME exists already"; exit 1; }
out=$(remote "runai training standard submit $NAME --project nglazman --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm $GPU --backoff-limit 50 --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"cd $REPO && bash $D/stage503/job503.sh >> $D/adni/logs/$LOG 2>&1\"" 2>&1 < /dev/null) || { say "Run:ai refused it: $(tail -n 1 <<< "$out" | cut -c1-200)"; exit 1; }
echo "$NAME" >> submitted.txt; say "sent $NAME"
for ((n = 0; n < 18; n++)); do
    sleep 10
    say "$(remote "head -n 1 $R/adni/logs/$LOG 2> /dev/null | cut -c1-120; runai training standard describe $NAME --project nglazman 2>&1 | grep -E '^Phase|webhook|^ $NAME' | cut -c1-200" < /dev/null | tr '\n' ' ' | tr -s ' ')" | tee -a pods.log
    grep -q START pods.log && { say "SENT: it runs"; exit 0; }
done
say "SENT, but not running after three minutes"; exit 1
