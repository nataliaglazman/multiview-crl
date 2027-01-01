import json,sys
for line in sys.stdin:
    d=json.loads(line);print("\n##",d["world"],d["shared"],d["seed"])
    for k,v in d.items():
        if isinstance(v,dict): print(k.ljust(30)," ".join(f"{a[:16]} {b:.3f}" for a,b in v.items() if b is not None))
        elif isinstance(v,list): print(k.ljust(60),v)
