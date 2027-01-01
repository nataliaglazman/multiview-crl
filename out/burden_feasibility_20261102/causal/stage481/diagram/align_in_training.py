"""Diagram of a proposed change to the agnostic network (stage 476): alignment built into training. Made-up brains and bars, no patient data. Style of stage 471's shared_detail.py."""
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
W, H = 680, 622
T1, FLAIR, BOTH = "#378ADD", "#BA7517", "#7F77DD"
out = []
add = out.append


def text(x, y, s, c="ts", at="start"):
    add(f'<text class="{c}" x="{x}" y="{y}" text-anchor="{at}">{s}</text>')


def badge(x, y, k):
    add(f'<circle cx="{x}" cy="{y}" r="11" fill="#534AB7" stroke="#fff" stroke-width="2"/><text x="{x}" y="{y + 4.6}" text-anchor="middle" style="font-size:13px;font-weight:700;fill:#fff">{k}</text>')


def bars(x, base, heights, colour, pitch=7, width=5, extra=""):
    for i, h in enumerate(heights):
        add(f'<rect x="{x + i * pitch:.1f}" y="{base - h:.1f}" width="{width}" height="{h:.1f}" fill="{colour}" {extra}/>')


def outline(rx=15, ry=18, points=72):
    p = []
    for i in range(points):
        a = 2 * math.pi * i / points
        notch = sum(math.exp(-((math.remainder(a - t, 2 * math.pi)) / .11) ** 2) for t in (math.pi / 2, -math.pi / 2))
        r = 1 + .018 * math.cos(13 * a + .6) + .014 * math.cos(19 * a + 1.9) - .07 * notch
        p.append(f"{rx * r * math.cos(a):.1f} {ry * r * math.sin(a):.1f}")
    return "M" + "L".join(p) + "Z"


def panel(x, y, w, h):
    add(f'<rect class="panel" x="{x}" y="{y}" width="{w}" height="{h}" rx="12"/>')


def arrow(x0, y, x1):
    add(f'<path class="arr" d="M{x0} {y}H{x1}" marker-end="url(#tip)"/>')


def elbow(x0, y0, x, y1, x1, r=7):
    up = 1 if y1 > y0 else -1
    add(f'<path class="arr" d="M{x0} {y0}H{x - r}Q{x} {y0} {x} {y0 + up * r}V{y1 - up * r}Q{x} {y1} {x + r} {y1}H{x1}" marker-end="url(#tip)"/>')


add('<defs><marker id="tip" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M2 1L8 5L2 9" fill="none" stroke="#5F5E5A" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"/></marker>')
add(f'<g id="A" fill="none" stroke="currentColor" stroke-linejoin="round"><path vector-effect="non-scaling-stroke" d="{outline()}" fill="currentColor" fill-opacity=".14" stroke-width="1.4"/><path vector-effect="non-scaling-stroke" d="M0-16.6V-9M0 9V16.6"/>'
    '<path d="M-3.8-5Q-1.4-1-4.6 4M3.8-5Q1.4-1 4.6 4" stroke-width="2.2" stroke-linecap="round"/></g></defs>')

text(16, 28, "Alignment built into training", "tt")
text(16, 47, "The agnostic network with two changes, 1 and 2. Proposed, not tested yet. Bars are only for illustration.")

# ---- the network
panel(12, 62, 656, 262)
TOP, LOW, MID = 126, 256, 191
CODE = {TOP: [18, 30, 12, 24, 34, 15, 28, 20, 9, 25], LOW: [20, 28, 13, 22, 33, 17, 26, 22, 11, 23]}
WANT = {TOP: [34, 30, 27, 23, 18, 13, 9, 6, 4, 3], LOW: [33, 31, 26, 22, 19, 12, 10, 6, 5, 3]}
for y, scan, colour, c in ((TOP, "T1", T1, "blue"), (LOW, "FLAIR", FLAIR, "amber")):
    add(f'<use href="#A" transform="translate(54 {y})scale(1.7)" color="{colour}"/>')
    text(54, y + 47, f"{scan} scan", at="middle")
    arrow(87, y, 139)
    text(112, y - 9, "network", at="middle")
    add(f'<rect class="c-{c}" x="144" y="{y - 25}" width="84" height="50" rx="8"/>')
    bars(152, y + 18, CODE[y], colour)
    text(186, y - 33 if y == TOP else y + 42, f"{scan} code", "th", "middle")
    add(f'<rect class="c-green" x="470" y="{y - 28}" width="184" height="56" rx="8"/>')
    bars(484, y + 18, WANT[y], BOTH)
    text(564, y - 3, f"{scan} scan's", "tg")
    text(564, y + 13, "own patterns", "tg")
add(f'<path class="arr" d="M186 {TOP + 30}V{LOW - 30}" marker-start="url(#tip)" marker-end="url(#tip)"/>')
text(177, MID - 3, "usual match:", at="end")
text(177, MID + 13, "same person", at="end")
elbow(228, TOP, 257, MID - 14, 281)
elbow(228, LOW, 257, MID + 14, 281)
add(f'<rect class="c-purple" x="286" y="{MID - 36}" width="128" height="72" rx="8"/>')
text(350, MID - 4, "one shared", "tp", "middle")
text(350, MID + 14, "answer layer", "tp", "middle")
elbow(414, MID - 14, 441, TOP, 465)
elbow(414, MID + 14, 441, LOW, 465)
text(562, TOP - 38, "right answers", "th", "middle")
text(562, MID - 3, "each code still answers", at="middle")
text(562, MID + 13, "for its own scan only", at="middle")
badge(286, MID - 36, 1)
badge(470, TOP - 28, 2)
badge(470, LOW - 28, 2)

# ---- change 1
P = 338
panel(12, P, 322, 208)
badge(35, P + 24, 1)
text(54, P + 29, "One answer layer for both", "th")
text(66, P + 55, "now: a layer each")
text(202, P + 55, "new: one layer")
rows = (P + 68, P + 106)
for x0, hits in ((66, (2, 6)), (202, (3, 3))):
    for y, colour, hit in zip(rows, (T1, FLAIR), hits):
        for i in range(8):
            on = i == hit
            add(f'<rect x="{x0 + i * 13}" y="{y}" width="11" height="16" rx="2" fill="{BOTH if on else colour}" fill-opacity="{1 if on else .13}" stroke="{BOTH if on else colour}" stroke-opacity="{1 if on else .6}"/>')
    xs = [x0 + h * 13 + 5.5 for h in hits]
    add(f'<path d="M{xs[0]} {rows[0] + 17}L{xs[1]} {rows[1] - 1}" stroke="{BOTH}" stroke-width="2"/>')
for y, scan in zip(rows, ("T1", "FLAIR")):
    text(26, y + 12.5, scan)
for x, first, second in ((117, "same pattern can sit", "in different places"), (253, "same pattern,", "same place")):
    text(x, P + 142, first, at="middle")
    text(x, P + 158, second, at="middle")
text(26, P + 189, "The two codes should then line up better.")

# ---- change 2
panel(346, P, 322, 208)
badge(369, P + 24, 2)
text(388, P + 29, "Weakly shared patterns count less", "th")
text(362, P + 55, "now")
text(520, P + 55, "new")
share = [.95, .9, .85, .8, .74, .68, .62, .56, .5, .44, .38, .32]
base = P + 124
bars(362, base, [58 * r for r in share], BOTH, 10.6, 7.6)
bars(520, base, [58 * r for r in share], BOTH, 10.6, 7.6, 'fill-opacity=".2"')
bars(520, base, [58 * r ** 3 for r in share], BOTH, 10.6, 7.6)
for x in (362, 520):
    add(f'<path d="M{x - 2} {base + .5}h130" stroke="#B4B2A9"/>')
    text(x + 63, base + 18, "strongly → weakly shared", at="middle")
text(362, P + 173, "How strongly a pattern is shared is measured in")
text(362, P + 189, "people left out, so memorised matches don't count.")

text(16, 571, "What stays the same:", "th")
text(166, 571, "the usual match, the random filters, and no labels.")
text(16, 594, "After training:", "th")
text(166, 594, "the answer layer is thrown away. The two codes are used as they are, with no")
text(166, 610, "alignment step to apply afterwards.")

shade = {"blue": ("#E6F1FB", "#185FA5"), "amber": ("#FBF1E2", "#8A5510"), "purple": ("#EEEDFE", "#534AB7"), "green": ("#EAF3DE", "#3B6D11")}
css = ("text{font-family:'Liberation Sans',Arial,Helvetica,sans-serif}.tt{font-size:18px;font-weight:700;fill:#222220}.th,.tp{font-size:14px;font-weight:600;fill:#222220}.tp{fill:#3C3489}.ts,.tg{font-size:12px;fill:#55544F}.tg{fill:#27500A}"
       ".arr{fill:none;stroke:#5F5E5A;stroke-width:1.5px}.panel{fill:#FAFAF8;stroke:#D3D1C7}" + "".join(f".c-{k}{{fill:{a};stroke:{b}}}" for k, (a, b) in shade.items()))
label = "Proposed training of the agnostic network. T1 and FLAIR codes are matched as usual and both answer through one shared layer (change 1); each answers for its own scan, and weakly shared patterns count less (change 2)."
(HERE / "align.svg").write_text(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" aria-label="{label}"><style>{css}</style><rect width="{W}" height="{H}" fill="#fff"/>\n' + "\n".join(out) + "\n</svg>\n")
print(W, H)
