"""The rehearsal's stage 361 report: its own scorer on the made-up folder, only the parts stage 386 compares with (T1, measures).   python small361.py WORLD OUT.json"""
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "stage361"))
import test_groups361 as T

G, N, Q, adni = T.G, T.N, T.Q, Path(sys.argv[1]) / "adni"
G.DRAWS = N.DRAWS = 10
Q.SHUFFLES, Q.COPIES, Q.PARTS = 5, {"measures": 1, "lobes": 1}, (.16,)
G.VARIANTS = {"R": G.VARIANTS["R"]}
a = SimpleNamespace(adni=str(adni), anchors=str(adni / "stage105/anchors.csv"), manifest=str(adni / "bank_n4_96/manifest.csv"), freesurfer=str(adni / "stage138/freesurfer.csv"), jobs=4,
                    homes=str(T.HERE.parent / "stage320/homes.json"), measure_names=str(T.HERE.parent / "stage138/measure_names.json"))
if not (adni / "stage320/score.json").exists():
    (adni / "stage320").mkdir()
    G.score(str(adni / "stage320/score.json"), a)
Q.score(sys.argv[2], a)
