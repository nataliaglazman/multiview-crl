#!/usr/bin/env bash
# Two copies of seed 42 are queued (-s42-b, loading on a slow machine; -s42-b-b, kept off it). Keep only one:
# suspend -b as soon as -b-b runs, or -b-b if -b gets back to training first. Never touches any other job.
cd "$(dirname "$0")"
L=/nfs/home/nglazman/crl-2/multiview-crl/out/burden_feasibility_20261102/adni/stage402/train_s42.log
r() { ssh -n -o BatchMode=yes -o ConnectTimeout=20 aicheadnode "$@"; }
base=$(r "grep -ac 'resumed after' $L") || exit 1
while :; do
    if s=$(r "runai training standard list --project nglazman | awk '\$1==\"burden-s402-s42-b\"{b=\$4} \$1==\"burden-s402-s42-b-b\"{c=\$4} END{print b, c}'; grep -ac 'resumed after' $L"); then
        read -r b c n <<<"$(tr '\n' ' ' <<<"$s")"
        if [ "${n:-0}" -gt "$base" ] && [ "$c" != Running ]; then drop=burden-s402-s42-b-b
        elif [ "$c" = Running ]; then drop=burden-s402-s42-b
        else drop=; fi
        if [ -n "$drop" ]; then
            echo "$(date) $b $c $n: suspend $drop"
            r "runai training standard suspend $drop --project nglazman" && break
        fi
    fi
    sleep 15
done
echo "guard done"
