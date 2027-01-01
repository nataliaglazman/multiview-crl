out = {}
for arm in sys.argv[2:]:
    with zipfile.ZipFile(f"{sys.argv[1]}/{arm}.npz") as z:
        b = z.read("bias.npy")
    n = struct.unpack("<H", b[8:10])[0]
    head = eval(b[10:10 + n].decode())
    assert head["descr"] == "<f8" and not head["fortran_order"] and head["shape"] == (1001, 253), head
    v = array.array("d", b[10 + n:])
    out[arm] = {g: [sum(v[r * 253 + j] * w for j, w in ws) for r in range(1001)] for g, ws in W.items()}
json.dump(out, sys.stdout)
