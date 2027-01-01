#!/bin/bash
# Stage 317: wait317.sh on what mock_job317.sh left (ssh and scp replaced by local ones). It must bring the report and the logs
# back except the one with a made-up subject ID, and refuse to read made-up numbers as ADNI's.
#   bash mock_wait317.sh MOCK_JOB_FOLDER
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd) W=$1 A=$1/checkout/out/burden_feasibility_20261102/adni H=$1/pc/stage317
mkdir -p "$H" "$W/ssh" && ln -s "$HERE/../stage305" "$W/pc/stage305" && cp "$HERE/plain317.py" "$H/"
printf '#!/bin/bash\nexec bash -c "${!#}"\n' > "$W/ssh/ssh"
printf '#!/bin/bash\nfrom=${@: -2:1}; exec cp "${from#*:}" "${@: -1}"\n' > "$W/ssh/scp"
chmod +x "$W"/ssh/*
echo "2026-01-01 00:00:00 JOB DONE" >> "$A/logs/stage317.log"  # its last line is the refusal of a changed scorer
PATH=$W/ssh:$PATH S317_HOME=$H S317_REMOTE=$A S317_POLL=1 bash -c "$(cat "$HERE/wait317.sh")" > "$W/wait.log" 2>&1
cat "$W/wait.log" | cut -c1-230; ls "$H" "$H/logs" | tr '\n' ' '; echo
[ -s "$H/score.json" ] && [ -s "$H/logs/score.log" ] && [ -s "$H/logs/stage317.log" ] && [ ! -e "$H/logs/read0.log.log" ] \
    && grep -q 'not copied (looks like a subject ID on 1 lines): stage317/logs/read0.log.log' "$W/wait.log" \
    && grep -q '^NOT READ: a gate fails' "$H/rules.txt" && echo "MOCK WAIT 317 PASSES"
