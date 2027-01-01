"""new417.py's `people` with the standard library only (the login node has no numpy): counts per study, nothing else. Reads the <labels> part of each GIF file.
usage: python3 count417.py EXTRA KEEP GIF"""
import array, ast, collections, math, os, sys, glob
import xml.etree.ElementTree as ET
two = lambda x: (f"Right {x}", f"Left {x}")
PARTS = [two("Lateral Ventricle"), two("Inf Lat Vent"), ("3rd Ventricle", "3rd Ventricle (Posterior part)"), ("4th Ventricle",), two("Thalamus Proper"), two("Caudate"), two("Putamen"), two("Pallidum"),
         two("Hippocampus"), two("Amygdala"), ("Brain Stem", "Pons"), two("Cerebellum Exterior") + two("Cerebellum White Matter") + tuple(f"Cerebellar Vermal Lobules {x}" for x in ("I-V", "VI-VII", "VIII-X"))]
OUTSIDE, STUDIES = ("Non-Brain Outer Tissue", "NonBrain Low", "NonBrain Mid", "NonBrain High"), ("SABRE", "EPAD", "PREVENTAD", "POPPY")
def npy(p):
    b = open(p, "rb").read(); n = int.from_bytes(b[8:10], "little"); return ast.literal_eval(b[10:10 + n].decode()), b[10 + n:]
h, b = npy(sys.argv[1] + "/train_ids.npy"); w = int(h["descr"][2:]) * 4; ids = [b[i * w:(i + 1) * w].decode("utf-32-le").rstrip("\0") for i in range(h["shape"][0])]
keep = array.array("q", npy(sys.argv[2])[1]); lost, got, zero = collections.Counter(), collections.defaultdict(list), collections.Counter()
for row in keep:
    name, who, visit = ids[row].split("/")
    if name not in STUDIES: continue
    d = f"{sys.argv[3]}/{name}/derivatives/GIF/{who}/{visit}"; f = [x for x in glob.glob(d + "/*_XML.xml") + glob.glob(d + "/anat/*_XML.xml") if os.path.getsize(x) > 1000]
    if len(f) != 1: lost[name, "no file"] += 1; continue
    try: v = {i.findtext("name").strip(): float(i.findtext("volumeProb")) for i in ET.parse(f[0]).getroot().find("labels").iter("item")}; s = [sum(v[n] for n in q) for q in PARTS]
    except Exception as e: sys.exit(f"a file does not fit: {type(e).__name__}")
    if min(s) <= 0:
        lost[name, "a size is 0"] += 1
        for k, x in enumerate(s): zero[PARTS[k][0]] += x <= 0
        continue
    got[name].append([math.log(x) for x in s] + [math.log(sum(x for n, x in v.items() if n not in OUTSIDE))])
def pct(x, p):
    x = sorted(x); k = p * (len(x) - 1); i = int(k); return x[i] + (k - i) * (x[min(i + 1, len(x) - 1)] - x[i])
use, far = {}, collections.Counter()
for k, z in got.items():
    q = [[pct(c, p) for p in (.25, .5, .75)] for c in zip(*z)]; bad = [[abs(x - m[1]) > 5 * (m[2] - m[0]) / 1.349 for x, m in zip(r, q)] for r in z]
    use[k] = sum(not any(r) for r in bad); lost[k, "far from the others"] += len(z) - use[k]
    for r in bad:
        for i, x in enumerate(r): far[PARTS[i][0] if i < 12 else "head size"] += x
print("people", sum(use.values()), use); print("left out", {f"{a}: {b}": c for (a, b), c in sorted(lost.items()) if c}); print("size 0 in", {k: c for k, c in zero.items() if c}, "| far in (first name of the structure)", {k: c for k, c in far.items() if c})
