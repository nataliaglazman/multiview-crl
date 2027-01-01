"""Stage 439, a look-up: scanner maker, field strength and model of the 1,121 training people, from the raw T1 (and FLAIR) headers on this PC. Prints counts only."""
import csv
import re
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

D = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(D), str(D / "causal/stage90")]
import pydicom

import adni_anchors as A
import longitudinal_ida_ids as ida

L = Path("/data/natalia/stage439/local")
MAKER = {"SIE": "Siemens", "GE": "GE", "PHI": "Philips"}


def find(subject, image):
    for root in ida.RAW:
        for p in Path(root).glob(f"{subject}/*/*/{image}"):
            for f in p.rglob("*.dcm"):
                return f


def header(f):
    d = pydicom.dcmread(f, stop_before_pixels=True, specific_tags=["Manufacturer", "ManufacturerModelName", "MagneticFieldStrength", "DeviceSerialNumber"])
    maker = str(d.get("Manufacturer", "")).upper().strip()
    maker = next((v for k, v in MAKER.items() if maker.startswith(k)), "other: " + maker if maker else "")
    model = re.sub(r"[\s_-]+", " ", str(d.get("ManufacturerModelName", "") or "")).strip().lower()
    field = float(d.get("MagneticFieldStrength") or 0)
    field = field / 1e4 if field > 100 else field
    return maker, model, f"{field:.1f}T" if field else "", str(d.get("DeviceSerialNumber", "") or "")


def person(s):
    ident = A.scan_identity(s, ida.REGISTERED, ida.RAW)
    out, every = {}, {}
    try:
        for i, (desc, day) in A.raw_series(s, ida.RAW).items():
            view = "flair" if A.KINDS["flair"].search(desc) else "t1" if A.KINDS["t1"].search(desc) else None
            if view and (f := find(s, i)):
                every[i] = (view, day, header(f))
        for v in ("t1", "flair"):
            w = ident.get(v) if ident else None
            if w:
                hit = {h for i, (vv, day, h) in every.items() if vv == v and (i == w["image_id"] or (not w["image_id"] and day == w["date"]))}
                if len({h[:3] for h in hit}) == 1:
                    out[v] = min(hit)
    except Exception as e:  # counted, never shown with the person
        return {"error": type(e).__name__}, []
    return out, [(day, h) for _, day, h in every.values()]


if __name__ == "__main__":
    who = [r["subject"] for r in csv.DictReader(open(L / "manifest.csv")) if r["split"] == "train" and r["excluded"] == "0"]
    with ProcessPoolExecutor(2) as p:
        got = list(p.map(person, who, chunksize=16))
    print(len(who), "training people; T1 header", sum("t1" in o for o, _ in got), "FLAIR header", sum("flair" in o for o, _ in got), "errors", Counter(o["error"] for o, _ in got if "error" in o))
    one = [o.get("t1") or o.get("flair") for o, _ in got]
    known = [h for h in one if h and all(h[:3])]
    print("maker, model and field known", len(known))
    print("T1 and FLAIR from the same model", sum(o["t1"][:3] == o["flair"][:3] for o, _ in got if "t1" in o and "flair" in o), "of", sum("t1" in o and "flair" in o for o, _ in got))
    print("maker/field", Counter((h[0], h[2]) for h in known).most_common())
    models = Counter(h[:3] for h in known)
    print("models", len(models), [(m, n) if n >= 8 else ("under 8", "") for m, n in models.most_common() if n >= 8], "people in models under 8:", sum(n for n in models.values() if n < 8))
    for k in (64, 32):
        print("models with at least", k, "people:", sum(n >= k for n in models.values()), "holding", sum(n for n in models.values() if n >= k))
    two = [len({d for d, _ in e}) > 1 for _, e in got]
    print("people with raw T1 or FLAIR on two or more dates", sum(two), "; on two maker/model/field", sum(len({h[:3] for _, h in e}) > 1 for _, e in got), "; serial known for", sum(bool(h[3]) for h in known), "; two serials", sum(len({h[3] for _, h in e if h[3]}) > 1 for _, e in got))
