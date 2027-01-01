#!/bin/bash
# Stage 315: where each of the nine runs is, from its own training log (Run:ai's list calls running jobs "Failed", so it is
# not used). Runs on the cluster's head node. Stage 313's status313.sh, adapted.
A=/nfs/home/nglazman/crl-2/multiview-crl/out/burden_feasibility_20261102/adni
now=$(date +%s)
for s in 42 1 2; do
    for u in 256 128 64; do
        tag=P${u}_s$s; f=$A/logs/adni_n4_192_codebatch_predict0_c${u}_20k_j3_aerecon5_scanonly_s$s.log; o=$A/logs/stage315_$tag.log
        if [ -e "$A/stage315/DONE_$tag" ]; then echo "$tag DONE, read at $(cat "$A/stage315/stops/$tag.txt")"; continue; fi
        [ -e "$o" ] || { echo "$tag waiting for a GPU"; continue; }
        card=$(grep -a -o 'gpu .*' "$o" | tail -1 | sed -E 's/gpu (Tesla |NVIDIA )?([A-Z0-9]+).*/\2/')
        [ -e "$f" ] || { echo "$tag starting on $card, errors $(grep -a -c -E 'REFUSED|Traceback' "$o")"; continue; }
        line=$(grep -a 's/step' "$f" | tail -1)
        echo "$tag step $(awk '{print $2}' <<< "$line") $(awk '{print $NF}' <<< "$line") on $card, log moved $(( now - $(stat -c %Y "$f") )) s ago, restarts $(grep -a -c '^resumed after step' "$f"), errors $(cat "$f" "$o" | grep -a -c -E 'Traceback|out of memory|REFUSED|did not finish')"
    done
done
