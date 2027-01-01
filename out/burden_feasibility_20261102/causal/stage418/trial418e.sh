#!/bin/bash
# Stage 418: three levels on stage 409's made-up world, the fresh draw on stage 355's; the job itself, processor only.   bash trial418e.sh WORLD409 N_TRAIN levels|fresh [WORLD355]
set -uo pipefail
S=$(cd "$(dirname "$0")" && pwd) W=${1:?} D=out/burden_feasibility_20261102; cd "$W" || exit 1
export PATH=/home/ng24/miniconda3/envs/monai_env/bin:$PATH S409_TRAIN=$2 S409_PROCS=4 S418_THREADS=4
mkdir -p "$D/stage418e" "$D/adni/stage340"; cp "$S"/{RULES_E.md,levels418.py,look418.py,predict418.py,job418e.sh} "$D/stage418e/"
echo '{"t1": [0, 0.22, 0], "flair": [0, 0.89, 0]}' > "$D/adni/stage340/place.json"
sed -i -e "s/banks.sha256:[0-9a-f]*/banks.sha256:$(sha256sum "$D/stage364/banks.sha256" | cut -c1-12)/" -e "s/place.json:da16d7601f53/place.json:$(sha256sum "$D/adni/stage340/place.json" | cut -c1-12)/" -e 's/--procs 16/--procs 6/' "$D/stage418e/job418e.sh"
(cd "$D/stage418e" && sha256sum RULES_E.md levels418.py look418.py predict418.py job418e.sh > frozen_e.sha256)
if [ "$3" = fresh ]; then # another adni folder, stage 355's trial, beside the same code
    N=$W/fresh/$D; [ -e "$N" ] || { mkdir -p "$N/adni"; for x in "$W/$D"/*; do [ "$(basename "$x")" = adni ] || ln -s "$x" "$N/"; done; ln -s "$W/$D/../regional_pilot_20261028" "$W/fresh/out/"; for x in data models training utils eval; do ln -s "$W/$x" "$W/fresh/"; done
        for b in bank_n4_192 bank_n4_64 bank_n4_96; do ln -s "$4/$b" "$N/adni/"; done; ln -s "$W/$D/adni/stage340" "$N/adni/"; mkdir -p "$N/adni/stage355"; cp "$4/place.json" "$N/adni/stage355/"
        rm "$N/stage418e"; }
    rm -rf "$N/stage418e"; cp -r "$W/$D/stage418e" "$N/stage418e"
    sed -i 's/^timeout 1200 bash.*$//' "$N/stage418e/job418e.sh"; (cd "$N/stage418e" && sha256sum RULES_E.md levels418.py look418.py predict418.py job418e.sh > frozen_e.sha256)
    cd "$W/fresh" || exit 1
fi
bash "$D/stage418e/job418e.sh" "$3"
