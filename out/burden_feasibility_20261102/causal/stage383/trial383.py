"""Both programs on one made-up world, the second against the first.   python trial383.py FOLDER"""
import json, sys
import hippo383 as Q, recount383 as R, test383 as X
f = sys.argv[1]
Q.PAIR = {"512": Q.PAIR["512"]}
w = X.world("itself", 3)
saved = {}
d = Q.analyse(*w, saved, 7, lambda _: ("straight", "curved"), widths=Q.PAIR)
d["checks"]["repeat"] = {"none": [0, 0]}
json.dump(d, open(f + "/s.json", "w")); Q.rule(f + "/s.json")
Q.load = lambda a: (*w, {})
sys.argv = ["x", f + "/r.json", f + "/s.json"]; R.main()
