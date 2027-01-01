"""27 Dec 2026, for the user's plot. Runs on the login node with plain Python (no numpy there), piped over ssh; writes nothing there. F16 with both scans SIDE BY SIDE comes from stage 371 Part A's saved
parts; R1 (averaged, side by side) and P1t (side by side) from stage 313's. Prints checks and group rows only. DRAWS (the runs drawn again, made with numpy) is put in front by run.sh."""
import array, json, math, re, struct, zipfile, io
A = "/nfs/home/nglazman/crl-2/multiview-crl/out/burden_feasibility_20261102/adni/"
def npz(path):
    out = {}
    with zipfile.ZipFile(path) as z:
        for n in z.namelist():
            b = z.read(n); k = struct.unpack("<H", b[8:10])[0] if b[6] == 1 else struct.unpack("<I", b[8:12])[0]; at = (10 if b[6] == 1 else 12)
            h = eval(b[at:at + k].decode().replace("true", "True")); d = b[at + k:]; t = h["descr"]
            assert not h["fortran_order"]
            if t in ("<f8", "<f4", "<i8"): v = array.array({"<f8": "d", "<f4": "f", "<i8": "q"}[t]); v.frombytes(d)
            elif t[1] == "U": w = 4 * int(t[2:]); v = [d[i:i + w].decode("utf-32-le").rstrip("\0") for i in range(0, len(d), w)] if w else []
            else: continue
            out[n[:-4]] = (h["shape"], v)
    return out
def stage313(k):
    z = npz(A + f"stage313/score/parts/read_{k}.npz"); names = z["names"][1]; m = len(names)
    assert z["r2"][0] == (3, m) and z["boot"][0] == (3, 1000, m) and z["held"][1][0] == 272
    r, b = z["r2"][1], z["boot"][1]
    return names, {x: [[r[s * m + j]] + [b[(s * 1000 + d) * m + j] for d in range(1000)] for s in range(3)] for j, x in enumerate(names)}
def part_a(k, how):
    got = {}
    for i in range(18):
        z = npz(A + f"stage371/parts/bias_{k}_{how}_{i}.npz"); names = z["names"][1]; m = len(names); u = z["unread"][1]
        assert z["unread"][0] == (3, 1001, m) and z["held"][1][0] == 272
        for j, x in enumerate(names): got[x] = [[1 - u[(s * 1001 + d) * m + j] for d in range(1001)] for s in range(3)]
    return got
N, Ra = stage313("R1_average"); nb, Rb = stage313("R1_both"); na, Ab = stage313("P1t_both"); Fb = part_a("F16", "side"); assert N == nb == na and set(N) == set(Fb) and len(N) == 253
def far(p, q): return max(abs(p[x][s][0] - q[x][s][0]) for x in N for s in range(3)), max(abs(u - v) for x in N for s in range(3) for u, v in zip(p[x][s][1:], q[x][s][1:]))
print("CHECK Part A's R1 side by side against stage 313's read_R1_both: largest difference r2 %.1e, resamples %.1e" % far(part_a("R1", "side"), Rb))
for how in ("T1", "FLAIR"):
    f = part_a("F16", how); print("F16ONE", how, json.dumps({x: [round(f[x][s][0], 9) for s in range(3)] for x in N}))
print("F16SIDE", json.dumps({x: [round(Fb[x][s][0], 9) for s in range(3)] for x in N}))
Z = {"Ra": Ra, "Ab": Ab, "Rb": Rb, "Fb": Fb}
mid = lambda a, b, c: sorted((a, b, c))[1]
M = {k: {x: mid(*(z[x][s][0] for s in range(3))) for x in N} for k, z in Z.items()}
B = {k: {x: [mid(*(z[x][DRAWS[k][d][i]][d + 1] for i in range(3))) for d in range(1000)] for x in N} for k, z in Z.items()}
P = [("Fb", "Ra"), ("Fb", "Ab"), ("Fb", "Rb"), ("Ra", "Ab")]
def cut(v, q): v = sorted(v); p = q * (len(v) - 1); i = math.floor(p); return v[i] + (p - i) * (v[min(i + 1, len(v) - 1)] - v[i])
def row(ids):
    o = [round(sum(M[k][x] for x in ids) / len(ids), 4) for k in ("Fb", "Ra", "Rb", "Ab")]
    for a, b in P:
        g = [sum(B[a][x][d] - B[b][x][d] for x in ids) / len(ids) for d in range(1000)]; o += [round(cut(g, .025), 4), round(cut(g, .975), 4)]
    return o
I='37+96,9,127,30+89;29+88,12+71;61+120,11+70,65+124,53+112,16+75,42+101;1,17+76,18+77;128,2,4,3,5,6;149,154,153,152,155;7,21+80,69,66+125'
C='56+115,55+114,15+74,36+95,39+98,51+110,43+102,45+104,47+106,46+105,25+84;52+111,57+116,31+90,59+118,49+108;58+117,40+99,32+91,13+72,26+85,62+121,24+83,44+103,60+119;35+94,23+82,48+107,38+97;50+109,34+93,54+113,14+73;129+130'
ex=lambda t,x:['ST'+a+x for a in t.split('+')]
o={}
for g,t in enumerate(I.split(';')):
    for r in t.split(','): o[r+'SV']=row(ex(r,'SV'))
    o['inside group %d'%g]=row([a for r in t.split(',') for a in ex(r,'SV')])
for x in('CV','SA','TA'):
    for g,t in enumerate(C.split(';')):
        for r in t.split(','): o[r+x]=row(ex(r,x))
        o['cortex group %d %s'%(g,x)]=row([a for r in t.split(',') for a in ex(r,x)])
    o['all cortex '+x]=row([a for r in C.replace(';',',').split(',') for a in ex(r,x)])
o['all 253']=row(N);o['runs, all 253']=[[round(sum(Z[k][x][s][0] for x in N)/253,4) for s in range(3)] for k in('Fb','Ra','Rb','Ab')]
print('\n'.join('ROW '+json.dumps(k)+':'+json.dumps(v,separators=(',',':')) for k,v in o.items()));print('lines',len(o))
