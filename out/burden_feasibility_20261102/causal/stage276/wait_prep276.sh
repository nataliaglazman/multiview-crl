#!/bin/bash
# Watch burden-s276-prep. Fetch prep.json (aggregates only). Read gates N and O and the kept count. If they pass, record
# gate E's values (recorded.env, recorded.json, a line in NOTES.md) before any training job is submitted; with
# AUTO_TRAIN=1 then run submit_s276.sh.
set -uo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
HOST=aicheadnode
REPO=/nfs/home/nglazman/crl-2/multiview-crl
R=$REPO/$D
OUT=$D/causal/stage276
PY=/home/ng24/miniconda3/envs/monai_env/bin/python
LOG=$R/adni/stage276/logs/prep.log
remote() { ssh -o BatchMode=yes "$HOST" "$@"; }
# Run:ai's phase, read as Running whenever a pod of the job runs (19 Dec: "Failed" shown for running jobs); a terminal
# phase counts only three polls in a row.
phase_of() {
    local out
    out=$(remote "runai training standard describe $1 --project nglazman 2>&1 \
        | awk '/^Phase:/{p=\$2} /Running Pods:/{r=\$3} /workload not found/{p=\"NotFound\"} END{print p, r}'")
    case "${out#* }" in [1-9]*) echo Running ;; *) echo "${out%% *}" ;; esac
}
lost=0
while true; do
    sleep 300
    last=$(remote "grep -a 'stage 276 PREP' $LOG 2> /dev/null | tail -n 1")
    tail1=$(remote "grep -aE '^(gate|extra:|selected|kept)' $LOG 2> /dev/null | tail -n 1")
    echo "$(date '+%F %H:%M') $(grep -vE '[0-9]{3}_S_[0-9]{3,5}' <<< "${tail1:0:120}")"
    case "$last" in *"PREP DONE"*|*"PREP FAILED"*) echo "$last"; break ;; esac
    phase=$(phase_of burden-s276-prep)
    case "$phase" in
        Succeeded|Failed|Completed|Error|NotFound)
            lost=$((lost + 1))
            echo "$(date '+%F %H:%M') Run:ai: $phase with no pod running (poll $lost of 3)"
            [ "$lost" -ge 3 ] && { sleep 60; break; } ;;
        *) lost=0 ;;
    esac
done
remote "grep -q 'stage 276 PREP DONE' $LOG" || { echo "$(date '+%F %H:%M') the prep job did not finish"; exit 1; }
f=$R/adni/stage276/prep.json
digest=$(remote "test -s $f && ! grep -aEq '[0-9]{3}_S_[0-9]{3,5}' $f && sha256sum $f") \
    || { echo "prep.json is missing or holds a subject ID"; exit 1; }
scp -q -o BatchMode=yes "$HOST:$f" "$OUT/prep.json"
[ "${digest%% *}" = "$(sha256sum "$OUT/prep.json" | cut -d' ' -f1)" ] || { echo "prep.json changed in the copy"; exit 1; }
"$PY" - "$OUT" <<'EOF' || { echo "$(date '+%F %H:%M') a prep gate fails: no training job is submitted"; exit 1; }
import json, sys, time
from pathlib import Path

out = Path(sys.argv[1])
p = json.loads((out / "prep.json").read_text())
d, b, o, g = p["dups"], p["bank192"], p["gate_o"], p["digests"]
checks = {
    "gate N (no kept pair or kept-ADNI pair with T1 r >= .80)": d["gate_n"],
    "gate O (1 mm extra bank: same people, own block mean best, median r >= .95)": o["gate_o"],
    "kept between 1,514 and 1,625 (equal passes at 48,000)": 1514 <= d["kept"] <= 1625 and d["equal_passes_step"] == 48000,
    "the 1 mm build kept every row of the 2 mm extra bank": b["kept"] == d["extra_rows"] and b["unfinished"] == 0,
    "the digests count the extra rows and name the kept list": g["X2"]["rows"] == d["extra_rows"]
        and g["X1"]["rows"] == d["extra_rows"] and g["keep_sha256"] == d["keep_sha256"],
}
for k, v in checks.items():
    print(f"{'passes' if v else 'FAILS '}  {k}")
print(f"extra rows {d['extra_rows']}; within-extra pairs {d['extra_pairs']} {d['extra_pairs_by_cohort']}; "
      f"extra-ADNI pairs {d['bank_pairs']}; byte copies {d['byte_copy_pairs']}; kept {d['kept']} {d['kept_by_cohort']}; "
      f"gate O own r {o['own_r']}, other max {o['other_r_max']}")
if not all(checks.values()):
    sys.exit(1)
keep, x2, x1 = d["keep_sha256"], g["X2"]["sha256"], g["X1"]["sha256"]
(out / "recorded.env").write_text(f"KEEP_SHA={keep}\nX2_DIGEST={x2}\nX1_DIGEST={x1}\n")
(out / "recorded.json").write_text(json.dumps({"A2": [x2, keep], "A1": [x1, keep]}, indent=1) + "\n")
with open(out / "NOTES.md", "a") as stream:
    stream.write(
        f"\n#### Recorded before any training job (gate E; wait_prep276.sh, {time.strftime('%d %b %H:%M')})\n\n"
        f"- burden-s276-prep's gates N and O pass; kept {d['kept']} of {d['extra_rows']} extra rows "
        f"({d['dropped']} dropped); equal passes at step {d['equal_passes_step']}.\n"
        f"- Kept list sha256 `{keep}`; 2 mm extra bank digest `{x2}` ({g['X2']['rows']} rows); 1 mm extra bank "
        f"digest `{x1}` ({g['X1']['rows']} rows). recorded.env holds the same values.\n")
print("recorded gate E's values in recorded.env, recorded.json and NOTES.md")
EOF
if [ "${AUTO_TRAIN:-0}" = 1 ]; then
    echo "$(date '+%F %H:%M') every prep gate passes; running submit_s276.sh"
    bash "$OUT/submit_s276.sh"
else
    echo "$(date '+%F %H:%M') every prep gate passes; training waits for the user's OK (submit_s276.sh)"
fi
