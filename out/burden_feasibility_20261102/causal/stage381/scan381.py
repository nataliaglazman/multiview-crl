"""Stage 381, Natalia's question (28 Dec, 01:46 their time): does the code add to the DTI measures only because it saw the FLAIR scan, which FreeSurfer did not? The label check again with each
code's T1 half alone and FLAIR half alone, and with lesion volume measured on FLAIR (UC Davis) taken out too. No training. Group results only.   python scan381.py OUT.json INPUT_FLAGS"""
import numpy as np

import left381 as L

ALL, LESIONS = "FreeSurfer + scanner + age, sex", "wmh_ucd"
CUT = {"": slice(None), "; T1": slice(0, 512), "; FLAIR": slice(512, None)}


def code_task(key):
    y = L.G["codes"][key]
    return key, {}, {ALL: y - L.cross(L.G["take"][ALL], y)} if key[1] == 0 else None, 0.0


def label_task(i):
    rows, labels, y = L.G["groups"][i]
    lesions = next((dict(zip(r.tolist(), v[:, xs.index(LESIONS)])) for r, xs, v in L.G["groups"] if LESIONS in xs), {})
    out = {x: {} for x in labels}
    for tag in ("", "; lesions out too"):
        keep = np.array([not tag or r in lesions for r in rows.tolist()])
        if keep.sum() < 250:
            continue
        r, v = rows[keep], y[keep]
        new, c = L.G["new"][r], L.G["take"][ALL][r]
        if tag:
            c = np.hstack([c, [[lesions[j]] for j in r.tolist()]])
        c = c[:, (np.abs(c - np.median(c, 0)) > 1e-9).sum(0) >= 10]
        v = (v - v.mean(0)) / v.std(0)
        e = v - L.cross(c, v)
        for j, x in enumerate(labels):
            out[x] |= {f"new people{tag}": int(new.sum()), ALL + tag: L.share(L.square(v[:, [j]], new) - (e[:, [j]] ** 2).sum(1), L.square(v[:, [j]], new), new)}
        for kind, left in L.G["left"].items():
            for cut, s in CUT.items():
                for name, order in (("", None), ("; other people", L.shuffled(new, 1))):
                    p = L.cross((left[r] if order is None else left[r][order])[:, s], e)
                    for j, x in enumerate(labels):
                        out[x][kind + cut + tag + name] = L.share(L.square(e[:, [j]], new) - (e[:, [j]] - p[:, [j]]).ravel() ** 2, L.square(v[:, [j]], new), new)
    return out


if __name__ == "__main__":
    L.code_task, L.label_task = code_task, label_task
    L.main()
