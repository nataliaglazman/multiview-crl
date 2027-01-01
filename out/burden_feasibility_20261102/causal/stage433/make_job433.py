"""Writes job433.sh from stage 418's job (its list of checked files and its module check), and frozen.sha256."""
import hashlib
import re
from pathlib import Path

H = Path(__file__).resolve().parent
old = (H.parent / "stage418/after/job_after418.sh").read_text()
files = {  # the codes, checked on the cluster on 29 Dec, 12:49 GMT
    "adni_n4_96_codebatch_predict0_aimlocal418_small256w0_c512_20k_j1p5_aeenc_scanonly_s{}_step20000": ("stage418p/exports", "f8c628f1c5e9 37534f1cee92 3b3016787b2d"),
    "adni_n4_96_codebatch_predict0_aimlocal418_small256w0_c512_20k_j1p5_aerecon_scanonly_s{}_step20000": ("stage418p/exports", "1cec25156042 f2863f0079d2 80ce84009981"),
    "adni_n4_96_codebatch_predict0_own256w4_c512_20k_j1p5_aeenc_scanonly_s{}_step20000": ("stage420/exports", "68917113942e 87f0fb8bf02d 1af4fd1f3766"),
    "adni_n4_96_codebatch_predict0_own256share_c512_20k_j1p5_aerecon_scanonly_s{}_step20000": ("stage420/exports", "019bbdb3e3d4 59127576dec5 8b55b1864066"),
    "adni_n4_192_codebatch_predict0_small256w4_c512_20k_j3_aeenc5_scanonly_s{}_step20000": ("stage421/exports", "3857422598ff ebeaf38d3ce8 41b5624b9ef7"),
    "ce{}": ("stage406", "5f2f9226934f b34df00c46b2 cd284c0ab532"), "ae{}": ("stage406", "eebfb3e72881 540bedce5ece 524cd78c59be"), "F16_s{}": ("stage330/joined", "8e14e1679c13 728fb4f9e34c 7fa6fdb5dec1")}
mine = [f"check $A/{d}/{n.format(s)}.npz {x}" for n, (d, sums) in files.items() for s, x in zip((42, 1, 2), sums.split())]
mine += [f"check {p} {x}" for p, x in (("$D/stage322/graph322.py", "6ce140ecf5ff"), ("$D/stage320/graph320.py", "1e56f5a786cf"), ("$A/bank_n4_96/manifest.csv", "1a894f8a0403"), ("$A/stage112b/demographics.csv", "143cb4c6fccb"),
                                       ("$A/stage112b/apoe.csv", "ab617cf2c3cd"), ("$A/stage115/upenn_plasma.csv", "97cbdc819ff1"), ("$A/stage146/tables/tau_pet.csv", "dc842590a0ab"), ("$A/stage406/ids.npy", "4536ed32a42e"))]
checks = [x for x in old.splitlines() if x.startswith("check ") and "/tables/" not in x and "bank_n4_96/" not in x.replace("_ids.npy", "") or x.startswith("check ") and x.split()[1].endswith("_ids.npy")]
path = re.search(r"^export PYTHONPATH=(.*)$", old, re.M)[1].replace("$H:", "$H:$D/stage418u:").replace(":$D:out", ":$D/stage322:$D/stage320:$D:out")
want = re.search(r"for m, d in (\{.*\})\.items\(\):", old)[1]
want = want.replace("'recount418u': 'stage418u', ", "").replace("'score418u': 'stage418u'", "'bio433': 'stage433', 'graph322': 'stage322', 'graph320': 'stage320', 'more_labels': 'stage187', 'biomarker_graph': 'stage187', 'adni_confounding': 'stage187', 'adni_anchors': 'stage187', 'score418u': 'stage418u'")
job = f'''#!/bin/bash
# Stage 433 (rules: RULES.md). Two processor jobs on saved codes, nothing is trained.   bash out/burden_feasibility_20261102/stage433/job433.sh graph|read
# graph: codes, people, the graph test, the marker as a node. read: waits for the people, then readings, links, the second program, and waits for the graphs before the result.
# Files with one row a person stay in adni/stage433. Always exits 0; the last line says how it ended. A pod that is started again keeps what is done.
set -uo pipefail
cd "$(dirname "$0")/../../.." || exit 0
WHAT=$1
export D=out/burden_feasibility_20261102
export A=$D/adni O=$D/adni/stage433 H=$D/stage433
mkdir -p "$O/logs"
stop() {{ echo "$(date '+%F %T') JOB FAILED ($WHAT): $*"; touch "$O/logs/$WHAT.failed"; exit 0; }}
check() {{ # FILE SHA
    [ "$(sha256sum "$1" 2> /dev/null | cut -c1-12)" = "$2" ] || stop "$1 is not the checked $2"
}}
rm -f "$O/logs/$WHAT.failed"
(cd "$H" && sha256sum -c --quiet frozen.sha256) || stop "a frozen file changed"
(cd "$D/stage418u" && sha256sum -c --quiet frozen_u.sha256) || stop "a file of stage 418 changed"
{chr(10).join(checks + mine)}
export CUDA_VISIBLE_DEVICES= PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore PYTHONDONTWRITEBYTECODE=1 MALLOC_MMAP_MAX_=0 MALLOC_TRIM_THRESHOLD_=100000000000
export PYTHONPATH={path}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
echo "$(date '+%F %T') START stage 433, $WHAT, on $(hostname); rules sha256 $(sha256sum "$H/RULES.md" | cut -c1-12)"
python - <<'END' || stop "a module comes from another place"
import importlib

for m, d in {want}.items():
    f = importlib.import_module(m).__file__
    assert f.split("/")[-2] == d, (m, f)
END
step() {{ # COMMAND JOBS
    [ -e "$O/logs/$1.done" ] && return
    python "$H/bio433.py" "$1" "$O" --adni "$A" --jobs "$2" > "$O/logs/$1.log" 2>&1 || stop "$1: $(tail -n 1 "$O/logs/$1.log" | cut -c1-250)"
    [ "$1" = result ] || touch "$O/logs/$1.done"
    echo "$(date '+%F %T') $1: $(tail -n 1 "$O/logs/$1.log" | cut -c1-300)"
}}
await() {{ # FILE OF THE OTHER JOB
    for _ in $(seq 720); do
        [ -e "$O/logs/$1.done" ] && return
        [ -e "$O/logs/graph.failed" ] && stop "the other job failed"
        sleep 10
    done
    stop "waited two hours for $1"
}}
J=${{S433_JOBS:-16}}
if [ "$WHAT" = graph ]; then
    step codes 1
    step people 1
    step graph "$J"
    step nodes "$J"
else
    await people
    step reads "$J"
    step links "$J"
    if [ ! -e "$O/logs/again.done" ]; then
        for n in {{c,e,q,r,a,b,w}}{{42,1,2}}; do echo "$n"; done | xargs -P "$J" -I @ sh -c '[ -e "$O/again/@.npz" ] || python "$H/again433.py" count "$O" --adni "$A" --name @' > "$O/logs/again.log" 2>&1 || stop "again: $(tail -n 1 "$O/logs/again.log" | cut -c1-250)"
        python "$H/again433.py" links "$O" --adni "$A" >> "$O/logs/again.log" 2>&1 || stop "again links: $(tail -n 1 "$O/logs/again.log" | cut -c1-250)"
        touch "$O/logs/again.done"
        echo "$(date '+%F %T') again: $(tail -n 1 "$O/logs/again.log")"
    fi
    await nodes
    step result 1
    python "$H/again433.py" compare "$O" > "$O/logs/compare.log" 2>&1 || stop "compare: $(tail -n 1 "$O/logs/compare.log" | cut -c1-250)"
fi
n=$(cat "$O"/*.json "$O"/*.txt "$O"/again/links.json "$O"/logs/*.log 2> /dev/null | grep -a -c -E '[0-9]{{3}}_S_[0-9]{{3,5}}' || true)
[ "$n" = 0 ] || stop "the outputs hold a subject ID ($n lines)"
echo "$(date '+%F %T') JOB DONE $WHAT"
'''
(H / "job433.sh").write_text(job)
print(len(checks), "+", len(mine), "checked files")
