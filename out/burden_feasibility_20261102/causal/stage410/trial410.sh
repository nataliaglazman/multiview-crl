#!/bin/bash
# The job script itself on the made-up people (rehearsal/).  bash trial410.sh
set -uo pipefail
S=$(cd "$(dirname "$0")" && pwd) M=$(readlink -f "$S/rehearsal") D=out/burden_feasibility_20261102
mkdir -p "$M/$D/stage410" "$M/bin"; cp "$S"/{RULES.md,core410.py,adni410.py,plan410.json,exports410.json} "$S/../stage371/measures371.json" "$M/$D/stage410/"
sed 's|^CHECKS$||' "$S/job410_template.sh" > "$M/$D/stage410/job410.sh"
ln -sf /home/ng24/miniconda3/envs/monai_env/bin/python "$M/bin/python"
printf '#!/bin/bash\nexec /home/ng24/miniconda3/envs/monai_env/bin/python "$@"\n' > "$M/bin/python.new"; chmod +x "$M/bin/python.new"; mv "$M/bin/python.new" "$M/bin/python"
export PATH=$M/bin:$PATH S410_SEGS=$M/data/ADNI_synthseg_segs_mni S410_MORE="--least 20"
cd "$M" && time bash "$D/stage410/job410.sh"
