import json
from pathlib import Path
c=json.loads((Path(__file__).parent/"cache26b.json").read_text())
print([k for k in c if k.startswith("none 6 own")], c["none 6 own T1"], c["none 6 own FLAIR"])
