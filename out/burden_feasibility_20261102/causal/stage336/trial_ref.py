"""Stage 313's own read command on the trial's made-up people (OUT KIND HOW ADNI)."""
import sys
from types import SimpleNamespace

out, kind, how, adni = sys.argv[1:]
sys.argv = ["trial", "read"]
import trial336  # noqa: E402,F401
import score315  # noqa: E402,F401
import score313 as Z  # noqa: E402

Z.read_cmd(SimpleNamespace(kind=kind, how=how, adni=adni, out=out))
