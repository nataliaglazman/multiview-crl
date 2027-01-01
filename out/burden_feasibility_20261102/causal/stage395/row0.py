"""Cluster, plain Python: the first row (everybody once) of price, bias and usual of saved bias parts, as JSON. Group averages only.   python3 row0.py FOLDER ARM..."""
import array
import json
import struct
import sys
import zipfile

out = {}
for arm in sys.argv[2:]:
    with zipfile.ZipFile(f"{sys.argv[1]}/{arm}.npz") as z:
        for key in ("price", "bias", "unread"):
            b = z.read(f"{key}.npy")
            assert b[:8] == b"\x93NUMPY\x01\x00"
            n = struct.unpack("<H", b[8:10])[0]
            head = eval(b[10:10 + n].decode())
            assert head["descr"] == "<f8" and not head["fortran_order"] and head["shape"][1] == 253, head
            out.setdefault(arm, {})[key] = array.array("d", b[10 + n:10 + n + 253 * 8]).tolist()
json.dump(out, sys.stdout)
