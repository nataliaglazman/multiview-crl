#!/bin/bash
# Writes job383.sh with the checksums of every file it uses (this stage's from here, the earlier ones as they are on the cluster and equal to this PC's where both exist).
cd "$(dirname "$0")" || exit 1; source ../stage368/resources.sh
here=$(for f in hippo383.py recount383.py codes328.json saved383.json; do echo "stage383/$f:$(sha256sum $f | cut -c1-12)"; done)
old="stage304/quick/both304.py stage281/score281.py stage281/core281.py stage260/score260.py stage251/score251.py stage187/adni_anchors.py stage187/code_to_code.py stage187/own_parts.py stage187/shared_measures.py stage187/adni_confounding.py stage90/panel_check.py"
there=$(remote "cd $R && sha256sum $old adni/stage105/anchors.csv adni/stage138/freesurfer.csv adni/bank_n4_64/manifest.csv adni/stage112b/demographics.csv" | awk '{print $2 ":" substr($1, 1, 12)}')
for f in $old; do [ "$(sha256sum ../$f | cut -c1-12)" = "$(grep "^$f:" <<< "$there" | cut -d: -f2)" ] || echo "DIFFERS HERE AND THERE: $f"; done
python3 - "$(echo $here $there)" <<'P'
import sys; open("job383.sh", "w").write(open("job383.template").read().replace("@PAIRS@", sys.argv[1]))
P
bash -n job383.sh && grep -c : job383.sh
