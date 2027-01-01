#!/bin/bash
# Stage 313: where each of the twelve runs is, from its own training log (Run:ai's list calls running jobs "Failed", so it
# is not used). Runs on the cluster's head node; prints steps, speed, how long since the log last moved, and errors.
A=/nfs/home/nglazman/crl-2/multiview-crl/out/burden_feasibility_20261102/adni
now=$(date +%s)
for s in 42 1 2; do
    for r in P1:c512_20k_j3_aerecon5 R256:c256_20k_j3_aeenc5 R128:c128_20k_j3_aeenc5 R64:c64_20k_j3_aeenc5; do
        tag=${r%%:*}_s$s; f=$A/logs/adni_n4_192_codebatch_predict0_${r##*:}_scanonly_s$s.log
        if [ -e "$A/stage313/DONE_$tag" ]; then echo "$tag DONE, read at $(cat "$A/stage313/stops/$tag.txt")"; continue; fi
        [ -e "$f" ] || { echo "$tag waiting for a GPU"; continue; }
        line=$(grep -a 's/step' "$f" | tail -1)
        echo "$tag step $(awk '{print $2}' <<< "$line") $(awk '{print $NF}' <<< "$line"), log moved $(( now - $(stat -c %Y "$f") )) s ago, restarts $(grep -a -c '^resumed after step' "$f"), errors $(grep -a -c -E 'Traceback|out of memory' "$f")"
    done
done
