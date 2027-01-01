#!/bin/bash
# Stage 321: rehearses submit321.sh and wait321.sh in full on the PC. Stand-ins for ssh, scp, df and runai act on a mock cluster
# checkout, the second visits are tiny files, and no job runs: this script writes 25 finished runs in its place. Nothing
# leaves the PC. Usage: bash rehearse321.sh FOLDER    (an empty scratch folder)
set -euo pipefail
M=$(realpath "${1:?usage: rehearse321.sh FOLDER}")
SRC=$(cd "$(dirname "$0")/../../../.." && pwd)
D=out/burden_feasibility_20261102
PC=$M/pc CLUSTER=$M/cluster T=$M/pc/$D/causal/stage321 R=$M/cluster/$D
mkdir -p "$M/bin" "$T" "$PC/$D/runs" "$PC/$D/logs" "$R/runs" "$R/logs" "$M/visits"
printf '%s\n' '#!/bin/bash' 'while [ "$1" = -o ]; do shift 2; done; shift' 'exec bash -c "$*"' > "$M/bin/ssh"
printf '%s\n' '#!/bin/bash' 'a=(); while [ $# -gt 0 ]; do case "$1" in -q) ;; -o) shift ;; *) a+=("${1#aicheadnode:}") ;; esac; shift; done' \
    'exec cp -- ${a[@]}' > "$M/bin/scp"
printf '%s\n' '#!/bin/bash' "echo \"\$*\" >> $M/runai.txt" 'echo " Workload  Type"' > "$M/bin/runai"
printf '%s\n' '#!/bin/bash' 'printf "Avail\n14000G\n"' > "$M/bin/df"
chmod +x "$M"/bin/*
for f in data eval models training utils; do ln -s "$SRC/$f" "$CLUSTER/"; done
ln -s "$SRC/out/regional_pilot_20261028" "$CLUSTER/out/"
for f in batch_price.py reference bank_causal_nofield_fixedpos; do ln -s "$SRC/$D/$f" "$R/"; done
ln -s "$SRC/$D/causal/stage301" "$R/stage301"
cp "$SRC/$D/causal/stage321/"*321.* "$SRC/$D/causal/stage321/job_train.sh" "$T/"
grep -v '\.npy$' "$SRC/$D/causal/stage321/cluster_files.txt" > "$T/cluster_files.txt"  # the code only: quick, and all it needs
printf '%s\n' '#!/bin/bash' 'echo "the scoring would start here"' > "$T/score321.sh"
python3 - "$M/visits" <<'PYTHON'
import hashlib, json, os, sys

root, sums = sys.argv[1], {}
for s in ("r90", "r60", "r30", "r00"):
    os.makedirs(f"{root}/{s}")
    for k in ("t1_04", "flair", "t1_04_res", "flair_res", "zc", "vox"):
        name = f"{s}/train_{k}.npy"
        open(f"{root}/{name}", "w").write(name * 100)
        sums[name] = hashlib.sha256((name * 100).encode()).hexdigest()
json.dump({"sha256": sums}, open(f"{root}/READY321.json", "w"))
open(f"{root}/scans.txt", "w").write("GATE 1 passes\n")
PYTHON
export PATH=$M/bin:$PATH S321_REPO=$CLUSTER S321_LOCAL=$M/visits S321_POLL=1
bad() { echo "REHEARSAL FAILS: $*"; exit 1; }
if bash "$T/submit321.sh" > "$M/refused.log" 2>&1; then bad "it submitted scripts that no test had passed"; fi
grep -q 'REFUSED: checks.txt has no line' "$M/refused.log" || bad "$(tail -1 "$M/refused.log")"
(cd "$T" && line=CHECKED && for f in visit321.py score321.py wait321.sh score321.sh pair321.py job_train.sh; do
    line="$line $f $(sha256sum $f | cut -c1-12)"; done && echo "$line" > checks.txt)
cp "$T/cluster_files.txt" "$M/files.txt"
sed -i '7s/^......../00000000/' "$T/cluster_files.txt"  # one file that is not the PC's
if DRY=1 bash "$T/submit321.sh" > "$M/other.log" 2>&1; then bad "it took another file for the PC's"; fi
grep -q "REFUSED: a file the runs use is not the PC's" "$M/other.log" || bad "$(tail -1 "$M/other.log")"
sed 's/$/.gone/' "$M/files.txt" | head -1 > "$T/cluster_files.txt"  # one that is missing
if DRY=1 bash "$T/submit321.sh" > "$M/gone.log" 2>&1; then bad "it did not miss a file"; fi
grep -q "REFUSED: a file the runs use is not the PC's" "$M/gone.log" || bad "$(tail -1 "$M/gone.log")"
cp "$M/files.txt" "$T/cluster_files.txt"
DRY=1 bash "$T/submit321.sh" > "$M/dry.log" 2>&1 || bad "the dry run: $(tail -1 "$M/dry.log")"
[ ! -e "$R/stage321" ] && ! grep -q submit "$M/runai.txt" && [ ! -e "$T/wait.pid" ] || bad "the dry run did something"
bash "$T/submit321.sh" > "$M/submit.log" 2>&1 || bad "$(tail -1 "$M/submit.log")"
[ "$(grep -c 'training standard submit burden-s321-s[67][0-9] ' "$M/runai.txt")" = 5 ] || bad "not five jobs"
grep -o "job_train.sh [0-9]*" "$M/runai.txt" | sort -u | tr '\n' ' '; echo
diff -r "$M/visits" "$R/stage321/visits" -x scans.txt && cmp "$T/pair321.py" "$R/stage321/pair321.py" && cmp "$T/job_train.sh" "$R/stage321/job_train.sh" \
    || bad "the copies differ"
if bash "$T/submit321.sh" > "$M/again.log" 2>&1; then bad "it submitted twice"; fi
grep -q 'REFUSED: already on the cluster' "$M/again.log" || bad "$(tail -1 "$M/again.log")"
for s in 66 67 68 69 70; do  # what the five jobs would leave
    echo "$(date '+%F %T') START stage 321, seed $s" > "$R/logs/stage321_s$s.log"
    for cell in S_r00 F_r90 F_r60 F_r30 F_r00; do
        n=ssl_uni_jitter_nopatch_restail_t104_causal_nofield_fixedpos_visits_${cell}_codebatch_predict1_c10_20k_a100_s$s
        mkdir "$R/runs/$n"; echo "$n" > "$R/runs/$n/model.pt"; echo "{}" > "$R/runs/$n/report.json"
        [ "$cell $s" = "F_r00 70" ] || printf 'step 20000 global\nDONE\n' > "$R/logs/$n.log"
    done
done
sleep 3
grep -q 'done 24;' "$T/wait.log" || bad "the watcher did not count 24 runs: $(tail -1 "$T/wait.log")"
printf 'step 20000 global\nDONE\n' > "$R/logs/$n.log"
for _ in $(seq 60); do grep -q 'wait321.sh done' "$T/wait.log" && break; sleep 0.5; done
grep -q 'copied back: 25 of 25 runs, checksums equal' "$T/wait.log" && grep -q 'the scoring would start here' "$T/wait.log" \
    || bad "$(tail -2 "$T/wait.log")"
[ "$(ls "$PC/$D/runs" | wc -l)" = 25 ] && [ "$(ls "$PC/$D/logs" | wc -l)" = 25 ] && [ "$(ls "$T/logs" | wc -l)" = 5 ] || bad "files are missing"
echo "REHEARSAL passes"
