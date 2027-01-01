#!/bin/bash
# Stage 330: submit330.sh and wait330.sh with ssh, scp and runai replaced by local ones that work in a folder laid out like
# the cluster's checkout. Each "submitted" job leaves the marks and logs its real script would. The watcher must submit
# the round's jobs once each and in order (the cut, the training once it is cut, the scoring once every run is marked), go on after
# being stopped, bring the report back but no file with a subject ID, and refuse to read made-up numbers as ADNI's.
#   bash mock_wait330.sh WORK_FOLDER SCORE.json CURVE.json
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd) W=$1 D=out/burden_feasibility_20261102
[ ! -e "$W" ] || { echo "$W exists"; exit 1; }
C=$W/cluster A=$W/cluster/$D/adni H=$W/pc/stage330
mkdir -p "$H" "$W/bin" "$A"/{logs,runs,stage330}
ln -s "$HERE/../stage305" "$HERE/../stage317" "$W/pc/"; cp "$HERE/score330.py" "$H/"
cp "$2" "$W/score.json"; cp "$3" "$W/curve.json"
printf '#!/bin/bash\nexec bash -c "${!#}"\n' > "$W/bin/ssh"
printf '#!/bin/bash\nfrom=${@: -2:1} to=${@: -1}; exec cp "${from#*:}" "${to#*:}"\n' > "$W/bin/scp"
cat > "$W/bin/runai" <<'EOT'
#!/bin/bash
# training standard submit NAME ... bash -c "cd REPO && bash D/stage330/SCRIPT ARGS >> LOG 2>&1"
[ "$3" = submit ] || exit 0
name=$4 cmd=${!#} W=$(cd "$(dirname "$0")/.." && pwd)
if [ "$name" = burden-s330-f16-s42-01 ] && [ ! -e "$W/refused" ]; then touch "$W/refused"; echo "error: the server is busy"; exit 1; fi
echo "$name" >> "$W/calls.txt"
log=$(sed 's/.*>> \([^ ]*\) .*/\1/' <<< "$cmd") args=$(sed 's/.*stage330\/\([^>]*\) >>.*/\1/' <<< "$cmd")
cd "$(sed 's/^cd \([^ ]*\) .*/\1/' <<< "$cmd")" || exit 1
A=out/burden_feasibility_20261102/adni O=out/burden_feasibility_20261102/adni/stage330
mkdir -p $O/{logs/r1,logs/r2,curves}
set -- $args
case $1 in
    job_cut.sh) echo "CUT" > $O/logs/cut_val_t1.log; touch $O/DONE_cut; echo "2026-01-01 00:00:00 JOB DONE cut, 480 files, 79G" >> "$log" ;;
    job_train.sh) [ -e $O/DONE_cut ] || echo "trained before the cut" >> "$W/wrong.txt"
        arm=$2 seed=$3; shift 3
        for g in "$@"; do
            n=adni_n4_192_${arm}_${g}_codebatch_predict0_c32_20k_j3_aeenc_scanonly_s$seed
            printf 'step 0 eval\nstep 20000 global 0.1\nDONE\n' > "$A/logs/$n.log"
            [ "$arm$g" = B64g09 ] && echo "a note on 012_S_3456" >> "$A/logs/$n.log"
            sed "s/\"region\": \"[^\"]*\"/\"region\": \"$g\"/; s/\"arm\": \"[^\"]*\"/\"arm\": \"$arm\"/" "$W/curve.json" > "$O/curves/${arm}_${g}_s$seed.json"
            echo 18000 > "$O/DONE_${arm}_${g}_s$seed"
        done
        echo "2026-01-01 00:00:00 JOB DONE arm $arm, seed $seed, regions $*" >> "$log" ;;
    job_score.sh) ls $O | grep -c '^DONE_.*_s' >> "$W/marks_at_scoring.txt"; cp "$W/score.json" "$O/score_r$2.json"
        echo SCORE > "$O/logs/r$2/score.log"; echo "2026-01-01 00:00:00 JOB DONE round $2" >> "$log" ;;
esac
EOT
chmod +x "$W"/bin/*
export PATH=$W/bin:$PATH S330_HOME=$H S330_REPO=$C S330_POLL=1
cp "$HERE/jobs_r1.txt" "$H/"; for a in "9" "2" "2 B16" "1 F16"; do bash "$HERE/submit330.sh" $a 2>&1 | head -1; done
bash -c "$(cat "$HERE/wait330.sh")" wait330.sh 1 > "$W/wait1.log" 2>&1 & pid=$!
for i in $(seq 200); do [ "$(wc -l < "$W/calls.txt" 2> /dev/null || echo 0)" -ge 9 ] && break; sleep .05; done
kill -9 $pid; wait $pid 2> /dev/null; echo "stopped the watcher after $(wc -l < "$W/calls.txt") submissions"
bash -c "$(cat "$HERE/wait330.sh")" wait330.sh 1 > "$W/wait2.log" 2>&1
cut -c1-220 "$W/wait2.log" | grep -v submitted | head -14
twice=$(sort "$W/calls.txt" | uniq -d | wc -l) first=$(head -1 "$W/calls.txt") last=$(tail -1 "$W/calls.txt") all=$(sort -u "$W/calls.txt" | wc -l)
echo "jobs submitted: $all, more than once: $twice (a job in flight when the watcher was stopped), first $first, last $last; runs marked when scoring began: $(cat "$W/marks_at_scoring.txt")"
[ ! -e "$W/wrong.txt" ] && [ "$all" = 26 ] && [ "$twice" -le 1 ] && [ "$first" = burden-s330-cut ] && [ "$last" = burden-s330-score1 ] && [ "$(cat "$W/marks_at_scoring.txt")" = 160 ] \
    && grep -q 'could not submit burden-s330-f16-s42-01 (error: the server is busy)' "$W"/wait[12].log && [ -s "$H/score_r1.json" ] && [ "$(ls "$H/curves" | wc -l)" = 160 ] \
    && [ "$(ls "$H/logs" | grep -c adni_n4_192)" = 159 ] && grep -q 'not copied (looks like a subject ID on 1 lines): logs/adni_n4_192_B64_g09' "$W/wait2.log" \
    && [ -z "$(ls -d "$H"/back.* 2> /dev/null)" ] && [ -s "$H/logs/r1/score.log" ] && grep -q '^NOT READ: a gate fails' "$H/rules_r1.txt" && echo "MOCK WAIT 330 round 1 PASSES"
# round 2, and a job that says it failed
printf 'burden-s330-f16-s1-00 F16 1 g00 g01\nburden-s330-f16-s2-00 F16 2 g00 g01\n' > "$H/jobs_r2.txt"
bash -c "$(cat "$HERE/wait330.sh")" wait330.sh 2 > "$W/wait3.log" 2>&1
[ "$(tail -3 "$W/calls.txt" | tr '\n' ' ')" = "burden-s330-f16-s1-00 burden-s330-f16-s2-00 burden-s330-score2 " ] && [ -s "$H/rules_r2.txt" ] && echo "MOCK WAIT 330 round 2 PASSES"
echo "2026-01-01 00:00:00 JOB FAILED: arm F16, seed 2, regions g01" >> "$A/logs/stage330_f16-s2-00.log"; rm "$A/stage330/DONE_F16_g01_s2"
bash -c "$(cat "$HERE/wait330.sh")" wait330.sh 2 > "$W/wait4.log" 2>&1; status=$?
tail -2 "$W/wait4.log" | cut -c1-200; [ $status = 1 ] && grep -q 'nothing scored' "$W/wait4.log" && echo "MOCK WAIT 330 failure PASSES"
