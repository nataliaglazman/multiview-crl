#!/bin/bash
# Stage 305: submit305.sh and wait305.sh with stand-ins for ssh, scp and runai. Nothing is written to the cluster and no
# job is submitted: submit305.sh's read-only checks go to the real cluster; its mkdir, copies and submissions are caught
# here. wait305.sh sees only a folder on the PC, where a stand-in scoring job hands back SCORE.json.
#   bash mock_submit305.sh WORK_FOLDER SCORE.json
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd) W=$1 SCORE=$(realpath "$2")
rm -rf "$W"; mkdir -p "$W/bin" "$W/pc/out/burden_feasibility_20261102/causal" "$W/cluster/adni/stage305/curves" "$W/cluster/adni/stage305/logs" "$W/cluster/adni/logs" "$W/home"
export MOCK=$W REAL_R=/nfs/home/nglazman/crl-2/multiview-crl/out/burden_feasibility_20261102 SCORE
cat > "$W/bin/ssh" <<'EOT'
#!/bin/bash
while [ "$1" = -o ]; do shift 2; done; shift; cmd="$*"
case "$cmd" in
    *"standard submit"*) bash -c "$cmd" ;;
    "mkdir -p "*) echo "mkdir caught" >> "$MOCK/caught.txt" ;;
    "sha256sum $REAL_R/stage305/"*) sha256sum "$MOCK/copied/${cmd##*/}" ;;
    *) if [ "${MOCK_ALL:-0}" = 1 ]; then bash -c "${cmd//$REAL_R/$MOCK/cluster}"; else exec /usr/bin/ssh -o BatchMode=yes -o ConnectTimeout=20 aicheadnode "$cmd"; fi ;;
esac
EOT
cat > "$W/bin/scp" <<'EOT'
#!/bin/bash
from="${@: -2:1}" to="${@: -1}"
case "$to" in aicheadnode:*) mkdir -p "$MOCK/copied"; cp "$from" "$MOCK/copied/" ;; *) f=${from#aicheadnode:}; cp "${f//$REAL_R/$MOCK/cluster}" "$to" ;; esac
EOT
cat > "$W/bin/runai" <<'EOT'
#!/bin/bash
name=$4; for last in "$@"; do :; done
printf '%s | %s arguments | %s\n' "$name" "$#" "$last" >> "$MOCK/submitted.txt"
if [ "$name" = burden-s305-score ]; then cp "$SCORE" "$MOCK/cluster/adni/stage305/score.json"; echo "2026 SCORING DONE" > "$MOCK/cluster/adni/logs/stage305_score.log"; fi
EOT
chmod +x "$W"/bin/*
export PATH=$W/bin:$PATH
cp -r "$HERE" "$W/pc/out/burden_feasibility_20261102/causal/stage305"
echo 'echo "stand-in watcher started"' > "$W/pc/out/burden_feasibility_20261102/causal/stage305/wait305.sh"
bash "$W/pc/out/burden_feasibility_20261102/causal/stage305/submit305.sh" > "$W/submit.txt" 2>&1; echo "submit305.sh: exit $?"; tail -n 3 "$W/submit.txt" | cut -c1-200
echo "caught: $(wc -l < "$W/submitted.txt") submissions, $(ls "$W/copied" | wc -l) files copied"
sed -n '1p;12p' "$W/submitted.txt"
sed 's/.*job_train.sh \([0-9]*\) \(.*\) >>.*/\1 \2/' "$W/submitted.txt" | awk '{for (i = 2; i <= NF; i++) print $1, $i}' | sort -u | wc -l | sed 's/$/ different (seed, parcel) runs/'
: > "$W/submitted.txt"
export MOCK_ALL=1 S305_HOME=$W/home S305_POLL=2
cp "$HERE/score305.py" "$W/home/"
echo "x JOB DONE" > "$W/cluster/adni/logs/stage305_s42_a.log"; echo '{}' > "$W/cluster/adni/stage305/curves/g00_s42.json"
printf 'step    50 global 6.0 0.2s/step\nstep   100 global 5.0 0.2s/step\n' > "$W/cluster/adni/logs/adni_n4_96_geo16_g00_x.log"
echo "person 012_S_3456" > "$W/cluster/adni/stage305/logs/bad.log"
bash -c "$(cat "$HERE/wait305.sh")" > "$W/wait.txt" 2>&1 &
sleep 5; for s in 42 1 2; do for i in $(seq -w 0 15); do touch "$W/cluster/adni/stage305/DONE_g${i}_s$s"; done; done
wait $!; echo "wait305.sh: exit $?"; cut -c1-180 "$W/wait.txt" | head -14; ls "$W/home" "$W/home/logs" | tr '\n' ' '
echo "x JOB FAILED: seed 42, parcels g03" > "$W/cluster/adni/logs/stage305_s42_a.log"
bash -c "$(cat "$HERE/wait305.sh")" 2>&1 | tail -n 1; echo "with a failed job: exit ${PIPESTATUS[0]}"
