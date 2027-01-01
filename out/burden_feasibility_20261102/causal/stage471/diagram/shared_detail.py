"""Diagram of the "shared detail" network (stage 418, attempt 25: aim418.py with lines from shared418.py). Made-up brains, no patient data.
Same style as matches.py (big and small matches).
  python shared_detail.py  -> detail_widget.svg (for the app: its own text and card classes), detail.svg and detail_dark.svg (own colours; detail.svg is for paper and slides)"""
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
W, H = 680, 750
T1, FLAIR, BOTH = "#378ADD", "#BA7517", "#7F77DD"
CARD, WIDE, ROW = 276, 146, 452  # left edge and width of the question cards; left edge of the answers
Y = 284  # where step 3 starts
out = []
add = out.append
n = lambda x: f"{x:.1f}".rstrip("0").rstrip(".").replace("-0.", "-.").removeprefix("0") if abs(x) >= .05 else "0"


def text(x, y, s, c="ts", mid=False):
    add(f'<text class="{c}" x="{x}" y="{y}"' + (' text-anchor="middle"' if mid else "") + f">{s}</text>")


def step(x, y, k, s):
    add(f'<g class="c-gray"><circle cx="{x + 9}" cy="{y - 5}" r="9.5"/><text class="ts" x="{x + 9}" y="{y - 1}" text-anchor="middle">{k}</text></g>')
    text(x + 26, y, s, "th")


def bars(x, base, heights, colour, scale):
    add(f'<path d="{"".join(f"M{n(x + 2.5 + 7 * i)} {base}v-{round(h * scale)}" for i, h in enumerate(heights))}" stroke="{colour}" stroke-width="5"/>')


def outline(rx=15, ry=18, points=72):
    p = []
    for i in range(points):
        a = 2 * math.pi * i / points
        notch = sum(math.exp(-((math.remainder(a - t, 2 * math.pi)) / .11) ** 2) for t in (math.pi / 2, -math.pi / 2))
        r = 1 + .018 * math.cos(13 * a + .6) + .014 * math.cos(19 * a + 1.9) - .07 * notch
        p.append(f"{n(rx * r * math.cos(a))} {n(ry * r * math.sin(a))}")
    return "M" + "L".join(p) + "Z"


def sulci(rx=15, ry=18):
    p = []
    for i, (deg, long) in enumerate(((-66, 3.6), (-42, 5), (-18, 3.6), (6, 5.4), (30, 3.6), (54, 4.6), (-114, 3.6), (-138, 5), (-162, 3.6), (174, 5.4), (150, 3.6), (126, 4.6))):
        a, bend = math.radians(deg), .25 if i % 2 else -.25
        x, y = (rx - .6) * math.cos(a), (ry - .6) * math.sin(a)
        b = math.atan2(-y, -x) + bend
        p.append(f"M{n(x)} {n(y)}l{n(long * math.cos(b))} {n(long * math.sin(b))}")
    return "".join(p)


def panel(x, y, w, h):
    add(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="12" style="fill:var(--surface-1);stroke:var(--border)"/>')


def arrow(x0, y, x1):
    add(f'<path class="arr" d="M{x0} {y}H{x1}" marker-end="url(#tip)"/>')


def elbow(x0, y0, x, y1, x1, r=7, tip=True):
    """Right, then up or down along x, then right."""
    up = 1 if y1 > y0 else -1
    path = f"M{x0} {y0}H{x1}" if y0 == y1 else f"M{x0} {y0}H{x - r}Q{x} {y0} {x} {y0 + up * r}V{y1 - up * r}Q{x} {y1} {x + r} {y1}H{x1}"
    add(f'<path class="arr" d="{path}" ' + ('marker-end="url(#tip)"/>' if tip else 'style="stroke-dasharray:3 4;opacity:.55"/>'))


A1, FLAIRS = [18, 30, 12, 24, 34, 15, 28, 20, 9, 25], ([20, 28, 13, 22, 33, 17, 26, 22, 11, 23], [30, 12, 26, 9, 19, 34, 14, 10, 29, 20])
OWN = {"T1": [24, 11, 30, 17, 27, 9, 21, 32], "FLAIR": [14, 29, 19, 33, 10, 25, 16, 22]}  # fine detail as measured
SHARED = {"T1": [16, 26, 20, 30, 12, 23, 17, 20], "FLAIR": [21, 13, 27, 18, 24, 12, 20, 28]}  # the other scan's detail, guessed
SAID = [14, 28, 18, 28, 14, 22, 19, 17]  # what T1's code says of it

add('<defs><marker id="tip" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M2 1L8 5L2 9" fill="none" stroke="context-stroke" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"/></marker>')
add(f'<path id="p" vector-effect="non-scaling-stroke" d="{outline()}"/>')
add('<g id="b" fill="none" stroke="currentColor" stroke-linejoin="round"><use href="#p" fill="currentColor" fill-opacity=".14" stroke-width="1.4"/><path vector-effect="non-scaling-stroke" d="M0-16.6V-9M0 9V16.6"/></g>')
for who, d, w in (("A", "M-3.8-5Q-1.4-1-4.6 4M3.8-5Q1.4-1 4.6 4", 2.2), ("B", "M-5-7Q-1.8-1.4-6 6M5-7Q1.8-1.4 6 6", 3.6)):
    add(f'<g id="{who}"><use href="#b"/><path fill="none" d="{d}" stroke="currentColor" stroke-width="{w}" stroke-linecap="round"/></g>')
add('<use id="o" href="#p" fill="none" stroke="currentColor" stroke-opacity=".55" stroke-linejoin="round"/>')
mark = lambda key, colour, edges, blobs: add(f'<g id="{key}"><path fill="none" stroke="{colour}" stroke-width="1.7" stroke-linecap="round" d="{edges}"/>' + "".join(f'<circle cx="{x}" cy="{y}" r="1.7" fill="{colour}"/>' for x, y in blobs) + "</g>")
mark("both", BOTH, "M-10.4-6.4q2.8 1.4 2.2 5M10.4-1.4q-2.9 1.3-2.4 5.2M-7.6 9.6q3-1.2 4.6 1.2", ((-3, -10.6), (4.2, 9.8)))
mark("t1only", T1, "M5.2-11.6q.6 2.8 3.8 2.6", ((-3.6, 2.6), (7.4, -3.6)))
mark("flaironly", FLAIR, "M-1.6-4.6q2.4-1 3.8 1", ((2.8, 3.4), (-10, 4.2)))
add("</defs>")

# ---- 1 and 2: before training
panel(12, 14, 656, 254)
step(28, 43, 1, "Measure fine detail")
text(54, 60, "filters for edges, blobs and brightness")
step(286, 43, 2, "Keep what both scans show")
text(312, 60, "a formula guesses the other scan's detail")
for y, scan, colour, only, other in ((103, "T1", T1, "t1only", "FLAIR"), (181, "FLAIR", FLAIR, "flaironly", "T1")):
    add(f'<use href="#A" transform="translate(54 {y})scale(1.35)" color="{colour}"/>')
    text(54, y + 39, f"{scan} scan", mid=True)
    arrow(80, y, 114)
    add(f'<g transform="translate(144 {y})scale(1.35)" color="{colour}"><use href="#o"/><use href="#{only}"/><use href="#both"/></g>')
    bars(176, y + 17, OWN[scan], colour, 1)
    text(176, y + 39, f"{scan}'s detail, 256 numbers", mid=True)
    arrow(238, y, 277)
    add(f'<g class="c-purple"><rect x="282" y="{y - 19}" width="108" height="38" rx="8"/><text class="th" x="336" y="{y + 5}" text-anchor="middle">linear formula</text></g>')
    arrow(390, y, 418)
    add(f'<g transform="translate(446 {y})scale(1.35)" color="{colour}"><use href="#o"/><use href="#both"/></g>')
    bars(478, y + 17, SHARED[scan], BOTH, 1)
    text(544, y - 3, f"{other}'s detail,")
    text(544, y + 13, f"guessed from {scan}")
x = 28
for colour, s, w in ((BOTH, "in both scans", 98), (T1, "only in T1", 80), (FLAIR, "only in FLAIR", 0)):
    add(f'<circle cx="{x + 4}" cy="241" r="4" fill="{colour}"/>')
    text(x + 13, 245, s)
    x += w
text(312, 237, "Fitted once on 1,121 people, before training. What only")
text(312, 253, "one scan shows can't be guessed, so it mostly drops out.")

# ---- 3: one scan, one code
step(20, Y + 27, 3, "Train one code, two tasks")
text(46, Y + 45, "The usual contrastive network.")
text(46, Y + 61, "Only the lower task is new.")
C = Y + 190
add(f'<g transform="translate(55 {C})scale(2.4)" color="{T1}"><use href="#A"/><path d="{sulci()}" stroke="currentColor" vector-effect="non-scaling-stroke"/></g>')
text(55, C + 69, "T1 scan", "th", True)
text(55, C + 87, "person A", mid=True)
arrow(99, C, 146)
text(121, C - 12, "network", mid=True)
add(f'<rect class="c-blue" x="152" y="{C - 28}" width="82" height="56" rx="8"/>')
bars(158, C + 20, A1, T1, 1.1)
text(193, C + 50, "code", "th", True)
text(193, C + 68, "512 numbers", mid=True)
text(20, Y + 322, "Training adds them up:", "th")
text(20, Y + 341, "big match + 4 × error in the detail")
text(20, Y + 364, "FLAIR has its own network and")
text(20, Y + 380, "code, and does the same.")
step(20, Y + 414, 4, "After training")
text(46, Y + 432, "The extra task is thrown away.")
text(46, Y + 448, "The code is used as usual.")

# ---- big match
panel(258, Y, 410, 204)
text(CARD, Y + 27, "Big match, as before", "th")
text(CARD, Y + 45, "pick the same person out of 32")
q = Y + 110
elbow(234, C - 10, 246, q, CARD - 5)
add(f'<g class="c-blue"><rect x="{CARD}" y="{q - 44}" width="{WIDE}" height="88" rx="8"/><text class="th" x="{CARD + WIDE // 2}" y="{q - 20}" text-anchor="middle">Whose FLAIR fits?</text></g>')
bars(CARD + WIDE / 2 - 34, q + 34, A1, T1, 1.1)
text(ROW + 104, Y + 45, "everyone's FLAIR code", mid=True)
rows = (Y + 79, Y + 131)
add(f'<rect class="c-green" x="{ROW}" y="{rows[0] - 23}" width="208" height="46" rx="8"/>')
for i, (y, who) in enumerate(zip(rows, "AB")):
    add(f'<use href="#{who}" x="475" y="{y}" color="{FLAIR}"/>')
    bars(502, y + 13, FLAIRS[i], FLAIR, .76)
    if who == "A":
        add(f'<g class="c-green"><text class="ts" x="581" y="{y + 4}">person A</text><text class="th" x="638" y="{y + 5}">✓</text></g>')
    else:
        text(581, y + 4, "person B")
text(ROW + 104, Y + 170, "… 32 people", mid=True)
elbow(CARD + WIDE, q, 436, rows[1], 455, tip=False)
elbow(CARD + WIDE, q, 436, rows[0], ROW - 5)
text(CARD, Y + 188, "A few strong features can be enough.")

# ---- shared detail
P = Y + 220
panel(258, P, 410, 232)
text(CARD, P + 27, "Shared detail, the extra task", "th")
text(CARD, P + 45, "say the 256 numbers that step 2 gives for this scan")
q = P + 122
elbow(234, C + 10, 246, q, CARD - 5)
add(f'<g class="c-purple"><rect x="{CARD}" y="{q - 44}" width="{WIDE}" height="88" rx="8"/><text class="th" x="{CARD + WIDE // 2}" y="{q - 20}" text-anchor="middle">What the code says</text></g>')
bars(CARD + WIDE / 2 - 27, q + 34, SAID, BOTH, 1.1)
text(ROW + 104, P + 72, "right answer, from the same T1 scan", mid=True)
add(f'<rect class="c-green" x="{ROW}" y="{q - 44}" width="208" height="88" rx="8"/>')
add(f'<g transform="translate(478 {q})scale(1.35)" color="{T1}"><use href="#o"/><use href="#both"/></g>')
bars(507, q + 18, SHARED["T1"], BOTH, 1.1)
add(f'<g class="c-green"><text class="ts" x="573" y="{q - 2}">FLAIR\'s detail,</text><text class="ts" x="573" y="{q + 14}">guessed</text><text class="th" x="638" y="{q + 15}">✓</text></g>')
add(f'<path class="arr" d="M{CARD + WIDE + 4} {q}H{ROW - 5}" marker-start="url(#tip)" marker-end="url(#tip)"/>')
text(CARD, P + 194, "All 256 numbers count, so a few strong features are not")
text(CARD, P + 210, "enough. What only one scan shows is hardly asked for.")

LABEL = ("How the shared detail network is trained. Step 1: filters measure edges, small blobs and brightness in T1 and in FLAIR, 256 numbers each. Step 2: a linear formula, fitted once on 1,121 people before training, "
         "guesses the other scan's detail; what only one scan shows mostly drops out. Step 3: one T1 code of 512 numbers has two tasks, the big match with FLAIR and saying the 256 shared numbers of the same T1 scan. Step 4: after training the extra task is thrown away.")
body = "\n".join(out)
(HERE / "detail_widget.svg").write_text(f'<svg viewBox="0 0 {W} {H}" width="100%" role="img" aria-label="{LABEL}">\n{body}\n</svg>\n')


def css(dark):
    shade = {"blue": ("#E6F1FB", "#185FA5", "#0C447C", "#85B7EB", "#B5D4F4"), "purple": ("#EEEDFE", "#534AB7", "#3C3489", "#AFA9EC", "#CECBF6"), "green": ("#EAF3DE", "#3B6D11", "#27500A", "#97C459", "#C0DD97"), "gray": ("#F1EFE8", "#5F5E5A", "#444441", "#B4B2A9", "#D3D1C7")}
    s = [":root{--surface-1:%s;--border:%s}" % (("#262624", "#4a4945") if dark else ("#FAFAF8", "#D3D1C7")),
         "text{font-family:'Liberation Sans',Arial,Helvetica,sans-serif}",
         ".t,.th{font-size:14px;fill:%s}.th{font-weight:%s}.ts{font-size:12px;fill:%s}" % (("#F1EFE8", 600, "#B4B2A9") if dark else ("#222220", 600, "#55544F")),
         ".arr{fill:none;stroke:%s;stroke-width:1.5px}" % ("#B4B2A9" if dark else "#5F5E5A")]
    for k, (pale, strong, ink, light, lightest) in shade.items():
        fill, stroke, word = (ink, light, lightest) if dark else (pale, strong, ink)
        s.append(f"rect.c-{k},.c-{k}>rect,.c-{k}>circle{{fill:{fill};stroke:{stroke}}}.c-{k}>text{{fill:{word}}}")
    return "".join(s)


for dark, name in ((False, "detail.svg"), (True, "detail_dark.svg")):
    (HERE / name).write_text(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" aria-label="{LABEL}"><style>{css(dark)}</style><rect width="{W}" height="{H}" fill="{"#1a1a19" if dark else "#ffffff"}"/>\n{body}\n</svg>\n')
