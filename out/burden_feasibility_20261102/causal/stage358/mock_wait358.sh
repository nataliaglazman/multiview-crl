#!/bin/bash
# Stage 358: wait358.sh on what mock_job358.sh left (ssh and scp replaced by local ones). It must bring the report and the logs back except the one with a made-up subject ID, and
# refuse to read made-up numbers as ADNI's.
#   bash mock_wait358.sh MOCK_JOB_FOLDER
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd) W=$1 A=$1/checkout/out/burden_feasibility_20261102/adni H=$1/pc/stage358
mkdir -p "$H" "$W/ssh" && for s in 305 317 342; do ln -s "$HERE/../stage$s" "$W/pc/stage$s"; done && cp "$HERE/lists358.py" "$H/"
printf '#!/bin/bash\nexec bash -c "${!#}"\n' > "$W/ssh/ssh"
printf '#!/bin/bash\nfrom=${@: -2:1}; exec cp "${from#*:}" "${@: -1}"\n' > "$W/ssh/scp"
chmod +x "$W"/ssh/*
echo "2026-01-01 00:00:00 JOB DONE" >> "$A/logs/stage358.log"  # its last line is the refusal of a changed script
PATH=$W/ssh:$PATH S358_PY=${MOCK_PY:-/home/ng24/miniconda3/envs/monai_env/bin/python} S358_HOME=$H S358_REMOTE=$A S358_POLL=1 bash -c "$(cat "$HERE/wait358.sh")" > "$W/wait.log" 2>&1
cut -c1-230 "$W/wait.log" | head -20; ls "$H" "$H/logs" | tr '\n' ' '; echo
[ -s "$H/score.json" ] && [ -s "$H/logs/score.log" ] && [ -s "$H/logs/stage358.log" ] && [ ! -e "$H/logs/read0.log.log" ] \
    && grep -q 'not copied (looks like a subject ID on 1 lines): stage358/logs/read0.log.log' "$W/wait.log" \
    && grep -q '^NOTHING IS DECIDED: a gate fails' "$H/rules.txt" && echo "MOCK WAIT 358 PASSES: wait358.sh $(sha256sum "$HERE/wait358.sh" | cut -c1-12)"
