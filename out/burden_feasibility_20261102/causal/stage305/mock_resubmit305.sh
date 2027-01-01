#!/bin/bash
# Stage 305: resubmit305.sh and both waiters with S305_TRY=2, with stand-ins for ssh, scp and runai. resubmit305.sh's read-only
# checks go to the real cluster and its copies are caught. The waiters see only a mock checkout, whose first scoring log ends in
# SCORING FAILED as on the cluster: the stand-in scoring job hands back SCORE.json, and the seed check runs whole on made-up codes.
#   bash mock_resubmit305.sh WORK_FOLDER SCORE.json
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd) W=$1 SCORE=$(realpath "$2") PY=/home/ng24/miniconda3/envs/monai_env/bin/python
CAUSAL=$(dirname "$HERE") ROOT=$(cd "$HERE/../../../.." && pwd) D=out/burden_feasibility_20261102
rm -rf "$W"; C=$W/checkout A=$W/checkout/$D/adni
mkdir -p "$W/bin" "$W/home" "$W/copied" "$A/logs" "$A/stage305/curves" "$A/stage305/logs" "$C/$D/stage305" "$C/out/regional_pilot_20261028" "$W/stage222" "$W/stage288"
cp -r "$ROOT/out/regional_pilot_20261028/shim" "$C/out/regional_pilot_20261028/"
for s in 222 288; do mkdir -p "$C/$D/stage$s"; cp "$CAUSAL/stage$s/"*.py "$C/$D/stage$s/"; done
cp "$HERE"/{score305,agree305}.py "$HERE/job_agree.sh" "$C/$D/stage305/"; cp "$HERE"/{agree305,score305}.py "$W/home/"
cp "$CAUSAL/stage222/seed_stability.py" "$W/stage222/"; cp "$CAUSAL/stage288/score288.py" "$W/stage288/"; ln -s "$PY" "$W/bin/python"
export MOCK=$W REAL=/nfs/home/nglazman/crl-2/multiview-crl SCORE PYTHONWARNINGS=ignore
cat > "$W/bin/ssh" <<'EOT'
#!/bin/bash
while [ "$1" = -o ]; do shift 2; done; shift; cmd="$*"
case "$cmd" in
    *"standard submit"*) bash -c "${cmd//$REAL/$MOCK/checkout}" ;;
    "sha256sum $REAL/out/burden_feasibility_20261102/stage305/"*) sha256sum "$MOCK/copied/${cmd##*/}" ;;
    *) if [ "${MOCK_ALL:-0}" = 1 ]; then bash -c "${cmd//$REAL/$MOCK/checkout}"; else exec /usr/bin/ssh -o BatchMode=yes -o ConnectTimeout=20 aicheadnode "$cmd"; fi ;;
esac
EOT
cat > "$W/bin/scp" <<'EOT'
#!/bin/bash
from="${@: -2:1}" to="${@: -1}"
case "$to" in aicheadnode:*) cp "$from" "$MOCK/copied/" ;; *) from=${from#aicheadnode:}; cp "${from//$REAL/$MOCK/checkout}" "$to" ;; esac
EOT
cat > "$W/bin/runai" <<'EOT'
#!/bin/bash
for last in "$@"; do :; done; echo "$4" >> "$MOCK/submitted.txt"; A=$MOCK/checkout/out/burden_feasibility_20261102/adni
if [ "$4" = burden-s305-score2 ]; then ( sleep 4; cp "$SCORE" "$A/stage305/score.json"; echo "x SCORING DONE" >> "$A/logs/stage305_score2.log" ) > /dev/null 2>&1 &
else setsid nohup bash -c "$last" > /dev/null 2>&1 < /dev/null & fi
EOT
chmod +x "$W"/bin/*; export PATH=$W/bin:$PATH
mkdir -p "$W/pc/a/b/c"; cp -r "$HERE" "$W/pc/a/b/c/stage305"; P=$W/pc/a/b/c/stage305
echo 'echo "stand-in, try $S305_TRY"' | tee "$P/wait305.sh" > "$P/wait_agree305.sh"
( cd "$P" && want="CHECKED AGAIN" && for f in score305.py job_score.sh job_agree.sh agree305.py wait305.sh wait_agree305.sh; do want="$want $f $(sha256sum $f | cut -c1-12)"; done; echo "$want" >> checks.txt )
bash "$P/resubmit305.sh" > "$W/resubmit.txt" 2>&1; echo "resubmit305.sh: exit $?; copied: $(ls "$W/copied" | tr '\n' ' ')"; cut -c1-170 "$W/resubmit.txt"; sleep 1; cat "$P/wait2.log" "$P/wait_agree2.log"
"$PY" - "$A" "$HERE" <<'EOT'
import sys
from pathlib import Path
sys.path.insert(0, sys.argv[2])
import test_agree305 as T
T.tree(Path(sys.argv[1]), (150, 70, 40))
EOT
for s in 42 1 2; do for i in $(seq -w 0 15); do touch "$A/stage305/DONE_g${i}_s$s"; done; done
echo "x JOB DONE" > "$A/logs/stage305_s42_a.log"; echo "x SCORING FAILED: join" > "$A/logs/stage305_score.log"; echo '{}' > "$A/stage305/curves/g00_s42.json"
echo "step 20000 global 0.1 0.5s/step" > "$A/logs/adni_n4_96_geo16_g00_x.log"
export MOCK_ALL=1 S305_HOME=$W/home S305_POLL=1 S305_TRY=2
bash -c "$(cat "$HERE/wait305.sh")" > "$W/wait2.txt" 2>&1 & a=$!
bash -c "$(cat "$HERE/wait_agree305.sh")" > "$W/wait_agree2.txt" 2>&1 & b=$!
wait $a; echo "wait305.sh: exit $?; last line: $(tail -n 1 "$W/wait2.txt" | cut -c1-120)"; wait $b; echo "wait_agree305.sh: exit $?; last line: $(tail -n 1 "$W/wait_agree2.txt" | cut -c1-120)"
echo "submitted: $(tr '\n' ' ' < "$W/submitted.txt")"; ls "$W/home" "$W/home/logs" | tr '\n' ' '; echo; tail -n 1 "$A/logs/stage305_agree.log"
