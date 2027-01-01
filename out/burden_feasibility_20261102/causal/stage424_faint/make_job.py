"""Writes job_faint424.sh from stage 424's job_read424.sh: the same checksums of the reader's files, this add-on's own files, stage 418's function and table. Run again after a change here."""
import hashlib
import re
from pathlib import Path

H = Path(__file__).resolve().parent
sha = lambda f: hashlib.sha256(Path(f).read_bytes()).hexdigest()[:12]
old = (H.parent / "stage424/job_read424.sh").read_text()
checks = [x for x in old.splitlines() if x.startswith("check $D/") or x.startswith("check eval/") or "vendor" in x and x.startswith("check $A")]
checks += ["check $A/stage212/parcels212.npz 9d7f0db99139", "check $A/stage384/local/people.npz ed14c1d7d228", "check $A/stage418d/local/own.npz a56133dc16d5", f"check $D/stage418k/levels_real418.py {sha(H.parent / 'stage418/levels_real418.py')}"]
checks += [f"check $H/{f} {sha(H / f)}" for f in ("RULES.md", "faint424.py", "groups419.json", "saved418.json")]
path = re.search(r"^export PYTHONPATH=.*$", old, re.M)[0]
job = f'''#!/bin/bash
# Add-on to stage 424 (rules: RULES.md), one CPU job, a few minutes, nothing trained; written by make_job.py.   bash out/burden_feasibility_20261102/stage424_faint/job_faint424.sh stage404|stage424
# Reads the codes of that stage's finished reading job (its saved products between people). Files with one row a person stay in adni/stage424_faint. Always exits 0; the last line says how it ended.
set -uo pipefail
cd "$(dirname "$0")/../../.." || exit 0
export D=out/burden_feasibility_20261102
export A=$D/adni H=$D/stage424_faint
stop() {{ echo "$(date '+%F %T') JOB FAILED: $*"; exit 0; }}
FROM=${{1:-}}
case "$FROM" in stage404 | stage424) ;; *) stop "not a reading job's folder: '$FROM'" ;; esac
export O=$A/stage424_faint/$FROM
check() {{ [ "$(sha256sum "$1" 2> /dev/null | cut -c1-12)" = "$2" ] || stop "$1 is not the checked $2"; }}
clean() {{ # refuse an output that names a person
    local n; n=$(cat "$@" 2> /dev/null | grep -a -c -E '[0-9]{{3}}_S_[0-9]{{3,5}}' || true)
    [ "$n" = 0 ] || stop "the outputs hold a subject ID ($n lines)"
}}
{chr(10).join(checks)}
tail -n 1 "$A/logs/${{FROM}}_read.log" 2> /dev/null | grep -aq "JOB DONE" || stop "the reading job of $FROM has not ended well"
[ -s "$A/$FROM/result.json" ] || stop "no result of $FROM"
cmp -s "$A/$FROM/local/people.npz" "$A/stage384/local/people.npz" || stop "$FROM read other people"
mkdir -p "$O/logs" || stop "no folder"
export PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export MALLOC_MMAP_MAX_=0 MALLOC_TRIM_THRESHOLD_=100000000000
{path}
echo "$(date '+%F %T') START faintest third, codes of $FROM, on $(hostname)"
python "$H/faint424.py" read "$O" --from "$A/$FROM" --own "$A/stage418d/local/own.npz" --function "$D/stage418k/levels_real418.py" --jobs 14 > "$O/logs/read.log" 2>&1 || stop "read: $(tail -n 1 "$O/logs/read.log" | cut -c1-300)"
echo "$(date '+%F %T') $(tail -n 1 "$O/logs/read.log")"
rm -f "$O/result.json" "$O/result.txt"
python "$H/faint424.py" result "$O" --from "$A/$FROM" > "$O/logs/result.log" 2>&1 || stop "$(tail -n 1 "$O/logs/result.log" | cut -c1-300)"
clean "$O/result.json" "$O/result.txt" "$O"/logs/*.log
cat "$O/result.txt"
echo "$(date '+%F %T') JOB DONE faintest third"
'''
(H / "job_faint424.sh").write_text(job)
print("written", len(checks), "checks")
