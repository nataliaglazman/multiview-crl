"""Writes stage 465's two job scripts from stage 463's, with this stage's own files and checksums.   python make_jobs465.py"""
import hashlib

sha = lambda f: hashlib.sha256(open(f, "rb").read()).hexdigest()[:12]
seen = [x for x in open("cluster_checks.txt").read().splitlines()]  # made on the cluster
assert len(seen) == 66 and all(len(x.split()) == 3 for x in seen)
FIRST = [x for x in seen if not any(y in x for y in ("/parts/", "/bias/", "stage431/"))]
SECOND = [x for x in seen if any(y in x for y in ("stage425/people", "stage460/", "stage431/"))]
CODE = "stage313/warm.py stage330/maps330.npz stage330/window330.py stage367/one367.py stage400/export400.py stage406/export406.py".split()


def swap(t, *pairs):
    for a, b, k in pairs:
        assert t.count(a) == k, (a, t.count(a))
        t = t.replace(a, b)
    return t


def job(name, out, files, mine, *pairs):
    L = open(f"../stage463/{name}").read().splitlines(True)
    at = [i for i, x in enumerate(L) if x.startswith("check ") and ("$A/" in x or "$H/" in x)]
    L[at[0]:at[-1] + 1] = [x + "\n" for x in files] + [f"check $H/{f} {sha(f)}\n" for f in mine]
    t = swap("".join(L), *pairs).replace("stage463", "stage465").replace("tage 463", "tage 465").replace("make_jobs463.py", "make_jobs465.py")
    assert not [x for x in t.splitlines() if "463" in x and "export463" not in x]
    open(out, "w").write(t)


if __name__ == "__main__":
    PATHS = "stage406 stage400 stage384 stage313 stage367 stage330 stage256 stage252 stage235 stage225 stage223 stage221 stage218 stage214 stage213 stage212 stage190 stage179 stage156 stage90".split()
    job("job_export463.sh", "job_export465.sh", [f"check $D/{f} {sha('../' + f)}" for f in CODE] + FIRST, ("NOTES.md", "netlist.py", "export463.py", "export465.py"),
        ("the codes of 8 networks", "the 8 mm layer and the codes of 15 networks", 1),
        ('{"export463": "stage463", "netlist": "stage463", "export384": "stage384"}', '{"export465": "stage465", "export463": "stage465", "netlist": "stage465", "export384": "stage384", "export406": "stage406", "export400": "stage400", "warm": "stage313", "window330": "stage330"}', 1),
        ("PYTHONPATH=$H:$D/stage384:$D:", "PYTHONPATH=$H:" + ":".join(f"$D/{x}" for x in PATHS) + ":$D:", 1), ('"$H/export463.py"', '"$H/export465.py"', 1))
    job("job_score463.sh", "job_score465.sh", [f"check $D/stage460/{f} {sha('../stage460/' + f)}" for f in ("score460.py", "nets460.py")] + SECOND, ("NOTES.md", "netlist.py", "score465.py", "recount465.py"),
        ("'score463': 'stage463', 'netlist': 'stage463'", "'score465': 'stage465', 'netlist': 'stage465', 'score460': 'stage460', 'nets460': 'stage460'", 1), ("PYTHONPATH=$H:$D/stage431c:", "PYTHONPATH=$H:$D/stage460:$D/stage431c:", 1),
        ('"$H/score463.py"', '"$H/score465.py"', 1), ('"$H/recount463.py"', '"$H/recount465.py"', 2))
    print("written")
