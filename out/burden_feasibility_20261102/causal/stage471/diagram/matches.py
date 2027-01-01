"""Diagram of the big match and the small matches (networks of stages 420 and 462). Made-up brains, no patient data.
  python matches.py  -> widget.svg (for the app: its own text and card classes), matches.svg and dark.svg (own colours; matches.svg is for paper and slides)"""
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
W, H = 680, 650
T1, FLAIR, BOX = "#378ADD", "#BA7517", "#7F77DD"
CARD, WIDE, ROW = 276, 146, 452  # left edge and width of the question cards; left edge of the answers
out = []
add = out.append
n = lambda x: f"{x:.1f}".rstrip("0").rstrip(".").replace("-0.", "-.").removeprefix("0") if abs(x) >= .05 else "0"


def text(x, y, s, c="ts", mid=False):
    add(f'<text class="{c}" x="{x}" y="{y}"' + (' text-anchor="middle"' if mid else "") + f">{s}</text>")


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


def panel(y, h):
    add(f'<rect x="258" y="{y}" width="410" height="{h}" rx="12" style="fill:var(--surface-1);stroke:var(--border)"/>')


def elbow(x0, y0, x, y1, x1, r=7, tip=True):
    """Right, then up or down along x, then right."""
    up = 1 if y1 > y0 else -1
    path = f"M{x0} {y0}H{x1}" if y0 == y1 else f"M{x0} {y0}H{x - r}Q{x} {y0} {x} {y0 + up * r}V{y1 - up * r}Q{x} {y1} {x + r} {y1}H{x1}"
    add(f'<path class="arr" d="{path}" ' + ('marker-end="url(#tip)"/>' if tip else 'style="stroke-dasharray:3 4;opacity:.55"/>'))


def answers(rows, draw):
    add(f'<rect class="c-green" x="{ROW}" y="{rows[0] - 23}" width="208" height="46" rx="8"/>')
    for i, (y, who) in enumerate(zip(rows, "ABC")):
        draw(i, y, who)
        if who == "A":
            add(f'<g class="c-green"><text class="ts" x="581" y="{y + 4}">person A</text><text class="th" x="638" y="{y + 5}">✓</text></g>')
        else:
            text(581, y + 4, f"person {who}")
    text(ROW + 104, rows[2] + 40, "… 32 people", mid=True)


A1, FLAIRS = [18, 30, 12, 24, 34, 15, 28, 20, 9, 25], ([20, 28, 13, 22, 33, 17, 26, 22, 11, 23], [30, 12, 26, 9, 19, 34, 14, 10, 29, 20], [10, 22, 33, 29, 9, 17, 24, 32, 15, 12])
Q, BOXES = [12, 26, 16, 32, 10, 28, 20, 8], ([13, 25, 18, 30, 11, 27, 18, 9], [28, 10, 30, 12, 24, 9, 14, 27], [8, 18, 9, 14, 33, 12, 30, 20])

lines = "".join(f"M-19 {n(-19 + 7.6 * i)}h38M{n(-19 + 7.6 * i)}-19v38" for i in range(6))
add('<defs><marker id="tip" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M2 1L8 5L2 9" fill="none" stroke="context-stroke" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"/></marker>')
add(f'<g id="b" fill="none" stroke="currentColor" stroke-linejoin="round"><path fill="currentColor" fill-opacity=".14" vector-effect="non-scaling-stroke" stroke-width="1.4" d="{outline()}"/><path vector-effect="non-scaling-stroke" d="M0-16.6V-9M0 9V16.6"/></g>')
for who, d, w in (("A", "M-3.8-5Q-1.4-1-4.6 4M3.8-5Q1.4-1 4.6 4", 2.2), ("B", "M-5-7Q-1.8-1.4-6 6M5-7Q1.8-1.4 6 6", 3.6), ("C", "M-2.4-2.6Q-1.2-.4-2.8 2M2.4-2.6Q1.2-.4 2.8 2", 1.5)):
    add(f'<g id="{who}"><use href="#b"/><path fill="none" d="{d}" stroke="currentColor" stroke-width="{w}" stroke-linecap="round"/></g>')
add(f'<g id="g"><path d="{lines}" stroke="{BOX}" stroke-width=".6" opacity=".6"/><path d="M3.8 3.8h7.6v7.6h-7.6z" fill="{BOX}"/></g></defs>')

# ---- one scan, one code
text(20, 40, "One code has to answer", "th")
text(20, 59, "both kinds of question", "th")
text(20, 98, "What is a match?", "th")
for i, line in enumerate(("Pick the same person out of 32:", "whose numbers are most alike?", "Training makes the right pair more", "alike and the wrong pairs less alike.")):
    text(20, 117 + 16 * i, line)
add(f'<g transform="translate(55 306)scale(2.4)" color="{T1}"><use href="#A"/><path d="{sulci()}" stroke="currentColor" vector-effect="non-scaling-stroke"/></g>')
text(55, 375, "T1 scan", "th", True)
text(55, 393, "person A", mid=True)
elbow(99, 306, 0, 306, 146)
text(121, 294, "network", mid=True)
add('<rect class="c-blue" x="152" y="278" width="82" height="56" rx="8"/>')
bars(158, 326, A1, T1, 1.1)
text(193, 356, "code", "th", True)
text(193, 374, "512 numbers", mid=True)
text(20, 566, "Training adds them up:", "th")
text(20, 585, "big match + 4 × average small match")
text(20, 617, "FLAIR has its own network and")
text(20, 633, "code, and does the same.")

# ---- big match
panel(16, 294)
text(CARD, 44, "Big match", "th")
text(CARD, 62, "1 question, about the whole brain")
elbow(234, 296, 246, 166, CARD - 5)
add(f'<g class="c-blue"><rect x="{CARD}" y="122" width="{WIDE}" height="88" rx="8"/><text class="th" x="{CARD + WIDE // 2}" y="146" text-anchor="middle">Whose FLAIR fits?</text></g>')
bars(CARD + WIDE / 2 - 34, 200, A1, T1, 1.1)
text(ROW + 104, 84, "everyone's FLAIR code", mid=True)
rows = (118, 166, 214)


def draw(i, y, who):
    add(f'<use href="#{who}" x="475" y="{y}" color="{FLAIR}"/>')
    bars(502, y + 13, FLAIRS[i], FLAIR, .76)


answers(rows, draw)
for y in rows[1:]:
    elbow(CARD + WIDE, 166, 436, y, 455, tip=False)
elbow(CARD + WIDE, 166, 436, rows[0], ROW - 5)
text(CARD, 280, "The code must keep what T1 and FLAIR share,")
text(CARD, 296, "but a few strong features can be enough.")

# ---- small matches
panel(326, 308)
text(CARD, 354, "Small matches", "th")
text(CARD, 372, "256 questions, one for each small box")
elbow(234, 316, 246, 492, CARD - 5)
for d in (10, 5):
    add(f'<rect class="c-purple" x="{CARD + d}" y="{448 - d}" width="{WIDE}" height="88" rx="8"/>')
add(f'<g class="c-purple"><rect x="{CARD}" y="448" width="{WIDE}" height="88" rx="8"/><text class="th" x="{CARD + WIDE // 2}" y="472" text-anchor="middle">Whose box 17 fits?</text></g>')
bars(CARD + WIDE / 2 - 27, 526, Q, BOX, 1.1)
text(CARD + WIDE // 2, 556, "same for every box", mid=True)
text(ROW + 104, 394, "everyone's box 17, from a second", mid=True)
text(ROW + 104, 410, "look at T1, moved a little", mid=True)
rows = (444, 492, 540)


def draw(i, y, who):
    add(f'<use href="#{who}" transform="translate(475 {y})rotate({(11, -9, 7)[i]})" color="{T1}"/><use href="#g" x="475" y="{y}"/>')
    bars(509, y + 13, BOXES[i], BOX, .76)


answers(rows, draw)
for y in rows[1:]:
    elbow(CARD + WIDE + 10, 492, 440, y, 454, 6, False)
elbow(CARD + WIDE + 10, 492, 440, rows[0], ROW - 5, 6)
text(CARD, 604, "The code must keep some detail from everywhere,")
text(CARD, 620, "because every box asks its own question.")

LABEL = ("One T1 code of 512 numbers answers two kinds of question. Big match: which of 32 FLAIR codes is from the same person. "
         "Small matches: for each of 256 small boxes, whose box in a second look at the T1 scans fits the code.")
body = "\n".join(out)
(HERE / "widget.svg").write_text(f'<svg viewBox="0 0 {W} {H}" width="100%" role="img" aria-label="{LABEL}">\n{body}\n</svg>\n')


def css(dark):
    shade = {"blue": ("#E6F1FB", "#185FA5", "#0C447C", "#85B7EB", "#B5D4F4"), "purple": ("#EEEDFE", "#534AB7", "#3C3489", "#AFA9EC", "#CECBF6"), "green": ("#EAF3DE", "#3B6D11", "#27500A", "#97C459", "#C0DD97")}
    s = [":root{--surface-1:%s;--border:%s}" % (("#262624", "#4a4945") if dark else ("#FAFAF8", "#D3D1C7")),
         "text{font-family:'Liberation Sans',Arial,Helvetica,sans-serif}",
         ".t,.th{font-size:14px;fill:%s}.th{font-weight:%s}.ts{font-size:12px;fill:%s}" % (("#F1EFE8", 600, "#B4B2A9") if dark else ("#222220", 600, "#55544F")),
         ".arr{fill:none;stroke:%s;stroke-width:1.5px}" % ("#B4B2A9" if dark else "#5F5E5A")]
    for k, (pale, strong, ink, light, lightest) in shade.items():
        fill, stroke, word = (ink, light, lightest) if dark else (pale, strong, ink)
        s.append(f"rect.c-{k},.c-{k}>rect{{fill:{fill};stroke:{stroke}}}.c-{k}>text{{fill:{word}}}")
    return "".join(s)


for dark, name in ((False, "matches.svg"), (True, "dark.svg")):
    (HERE / name).write_text(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" aria-label="{LABEL}"><style>{css(dark)}</style><rect width="{W}" height="{H}" fill="{"#1a1a19" if dark else "#ffffff"}"/>\n{body}\n</svg>\n')
