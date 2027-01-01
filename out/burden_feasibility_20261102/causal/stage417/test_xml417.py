"""A made-up GIF file with every section the real ones have: which version of new417.py can read it?"""
import importlib, sys, tempfile
from pathlib import Path
v = lambda k, q, x: f"<item><number>{k}</number><name>{q}</name><volumeProb>{x}</volumeProb><volumeCat>1</volumeCat><units>ml</units></item>"
import new417 as N
names = [q for p in N.PARTS.values() for q in p] + list(N.OUTSIDE)
xml = "<document><snr><item><tissue>1</tissue><value>9</value></item></snr><artefacts><item><name>Movement</name><value>0</value></item></artefacts><tissues>" + "".join(v(k, q, 500) for k, q in enumerate(("Non-Brain Outer Tissue", "Grey Matter", "Non-brain low"))) \
    + "</tissues><labels>" + "".join(v(k, q, 2) for k, q in enumerate(names)) + "</labels><agregates><item><number>1</number><name>Frontal Lobe GM Left</name></item></agregates></document>"
for m in ("new417", "new417_proposed"):
    with tempfile.TemporaryDirectory() as t:
        d = Path(t, "SABRE/derivatives/GIF/p/s/anat"); d.mkdir(parents=True); (d / "a_XML.xml").write_text(xml + " " * 1000)
        try:
            r = importlib.import_module(m).volumes(t, "SABRE/p/s"); print(m, "reads", len(r), "names of", len(names), "| sum", sum(r.values()))
        except Exception as e: print(m, "stops:", type(e).__name__, e)
