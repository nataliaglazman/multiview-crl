#!/bin/bash
# Stage 305: job_agree.sh, submit_agree305.sh and wait_agree305.sh with stand-ins for ssh, scp and runai. Nothing reaches the
# cluster but submit_agree305.sh's read-only checks. The waiter runs whole: it waits, "submits", the job runs in a mock
# checkout on made-up codes, and the aggregates and table come back.
#   bash mock_agree305.sh WORK_FOLDER
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd) W=$1 PY=/home/ng24/miniconda3/envs/monai_env/bin/python
CAUSAL=$(dirname "$HERE") ROOT=$(cd "$HERE/../../../.." && pwd) D=out/burden_feasibility_20261102
rm -rf "$W"; C=$W/checkout; mkdir -p "$W/bin" "$W/home" "$C/$D/adni/logs" "$C/$D/stage305" "$C/out/regional_pilot_20261028"
cp -r "$ROOT/out/regional_pilot_20261028/shim" "$C/out/regional_pilot_20261028/"
for s in 222 288; do mkdir -p "$C/$D/stage$s"; cp "$CAUSAL/stage$s/"*.py "$C/$D/stage$s/"; done
cp "$HERE/score305.py" "$C/$D/stage305/"
cp "$HERE"/{agree305,score305}.py "$W/home/"; mkdir -p "$W/stage222" "$W/stage288"; cp "$CAUSAL/stage222/seed_stability.py" "$W/stage222/"; cp "$CAUSAL/stage288/score288.py" "$W/stage288/"
ln -s "$PY" "$W/bin/python"
export MOCK=$W REAL=/nfs/home/nglazman/crl-2/multiview-crl PYTHONWARNINGS=ignore
cat > "$W/bin/ssh" <<'EOT'
#!/bin/bash
while [ "$1" = -o ]; do shift 2; done; shift; cmd="$*"
case "$cmd" in
    *"standard submit"*) bash -c "${cmd//$REAL/$MOCK/checkout}" ;;
    "sha256sum $REAL/out/burden_feasibility_20261102/stage305/"*) sha256sum "$MOCK/checkout/${cmd#sha256sum $REAL/}" ;;
    *) if [ "${MOCK_ALL:-0}" = 1 ]; then bash -c "${cmd//$REAL/$MOCK/checkout}"; else exec /usr/bin/ssh -o BatchMode=yes -o ConnectTimeout=20 aicheadnode "$cmd"; fi ;;
esac
EOT
cat > "$W/bin/scp" <<'EOT'
#!/bin/bash
from="${@: -2:1}" to="${@: -1}"; from=${from#aicheadnode:}; to=${to#aicheadnode:}
echo "$from -> $to" >> "$MOCK/copied.txt"; cp "${from//$REAL/$MOCK/checkout}" "${to//$REAL/$MOCK/checkout}"
EOT
cat > "$W/bin/runai" <<'EOT'
#!/bin/bash
for last in "$@"; do :; done; echo "$4 | $# arguments | $last" >> "$MOCK/submitted.txt"; setsid nohup bash -c "$last" > /dev/null 2>&1 < /dev/null &
EOT
chmod +x "$W"/bin/*; export PATH=$W/bin:$PATH
"$PY" - "$C/$D/adni" "$HERE" <<'EOT'
import sys
from pathlib import Path
sys.path.insert(0, sys.argv[2])
import test_agree305 as T
T.tree(Path(sys.argv[1]), (150, 70, 40))
EOT
mkdir -p "$W/pc/a/b/c"; cp -r "$HERE" "$W/pc/a/b/c/stage305"; echo 'echo "stand-in waiter started"' > "$W/pc/a/b/c/stage305/wait_agree305.sh"
( cd "$W/pc/a/b/c/stage305" && sum() { sha256sum "$1" | cut -c1-12; } && echo "CHECKED agree305.py $(sum agree305.py) job_agree.sh $(sum job_agree.sh) wait_agree305.sh $(sum wait_agree305.sh)" > checks_agree.txt )
bash "$W/pc/a/b/c/stage305/submit_agree305.sh" > "$W/submit.txt" 2>&1; echo "submit: exit $?; $(tail -n 1 "$W/submit.txt" | cut -c1-140)"; ls "$C/$D/stage305" | tr '\n' ' '; echo
export MOCK_ALL=1 S305_HOME=$W/home S305_POLL=1
echo "x still scoring" > "$C/$D/adni/logs/stage305_score.log"
bash -c "$(cat "$HERE/wait_agree305.sh")" > "$W/wait.txt" 2>&1 & w=$!
sleep 4; echo "submissions while scoring runs: $(cat "$W/submitted.txt" 2> /dev/null | wc -l)"; echo "x SCORING DONE" >> "$C/$D/adni/logs/stage305_score.log"
wait $w; echo "waiter: exit $?; submissions $(wc -l < "$W/submitted.txt"); $(cut -d'|' -f1,2 "$W/submitted.txt")"
cat "$C/$D/adni/logs/stage305_agree.log" | cut -c1-150; ls "$W/home" "$W/home/logs" | tr '\n' ' '; echo; head -n 4 "$W/home/agree.txt" | cut -c1-150
echo "person 012_S_3456" >> "$C/$D/adni/stage305/joined/x.txt"; sed -i 's/print("MEASURED", out, flush=True)/print("012_S_3456"); print("MEASURED", out, flush=True)/' "$C/$D/stage305/agree305.py"
sed "s/agree305.py:[0-9a-f]\{12\}/agree305.py:$(sha256sum "$C/$D/stage305/agree305.py" | cut -c1-12)/" "$HERE/job_agree.sh" > "$C/$D/stage305/job_agree.sh"
( bash "$C/$D/stage305/job_agree.sh" | tail -n 1 | sed 's/^/a log with a subject ID: /' ) &
( echo "x SCORING FAILED: test" > "$W/failed.log"; sed 's/stage305_score.log/failed_score.log/' "$HERE/wait_agree305.sh" > "$W/w.sh"; cp "$W/failed.log" "$C/$D/adni/logs/failed_score.log"; bash "$W/w.sh" 2>&1 | tail -n 1; echo "after a failed scoring job: exit ${PIPESTATUS[0]}" ) & wait
