#!/bin/bash
# G2 on the mock's own run, as it is and with two settings changed (in mock450.sh the pattern for the log matched two files).   bash g2_again450.sh WORK
W=$1; cd "$W/checkout" || exit 1; D=out/burden_feasibility_20261102 A=$D/adni; O=$A/stage450; N=adni_n4_96_s450_head128_codebatch_b64_predict0_c512_20k_j1p5_aeenc_scanonly_s42; export PATH=$W/bin:$PATH PYTHONDONTWRITEBYTECODE=1
for w in asis 's/"jitter": "1.5"/"jitter": "3.0"/' 's/"match_head": "128"/"match_head": "64"/'; do
    if [ "$w" = asis ]; then cp "$O/runs/$N/report.json" "$W/x.json"; else sed "$w" "$O/runs/$N/report.json" > "$W/x.json"; cmp -s "$W/x.json" "$O/runs/$N/report.json" && echo "nothing was changed"; fi
    echo "$w: $(python "$D/stage450/check450.py" run "$W/x.json" "$O/logs/$N.log" "$A/stage404/runs/adni_n4_96_s404_codebatch_b64_predict0_c512_20k_j1p5_aeenc_scanonly_s42/report.json" 42 100 50 "$W/y.json" 2>&1 | tail -n 1 | cut -c1-260)"
done
