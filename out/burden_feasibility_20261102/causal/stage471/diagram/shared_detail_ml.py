"""Technical diagram of the "shared detail" network (stage 418, attempt 25). Made-up brains; every formula and size is checked against the training code by check_shared_detail.py.
  python shared_detail_ml.py  -> ml_widget.svg (for the app: its own text and card classes), ml.svg and ml_dark.svg (own colours; ml.svg is for paper and slides)"""
import math
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
W, H = 680, 914
T1, FLAIR, BOTH, GRAY = "#378ADD", "#BA7517", "#7F77DD", "#888780"
out = []
add = out.append
n = lambda x: f"{x:.1f}".rstrip("0").rstrip(".").replace("-0.", "-.").removeprefix("0") if abs(x) >= .05 else "0"


def m(s):
    """Formula: letters in italics, "words" upright, _ and ^ with one character or {several}."""
    parts = []
    for word, low, high, one in re.findall(r'"([^"]*)"|_(\{[^}]*\}|.)|\^(\{[^}]*\}|.)|(.)', s):
        for t, to in ((low.strip("{}"), 1), (high.strip("{}"), -1)):
            parts += [(x, to, x.islower()) for x in re.findall(r"[a-zσ]+|[^a-zσ]+", t)]
        if word or one:
            parts.append((word or one, 0, not word and bool(re.match(r"[A-Za-zστẑŷ\u0303]", one))))
    made, at = [], 0
    for t, to, italic in parts:
        if made and made[-1][0] == (to, italic):
            made[-1][1] += t
        else:
            made.append([(to, italic), t])
    s = ""
    for (to, italic), t in made:
        want = {0: 0, 1: 3.5, -1: -5}[to]
        move = f' dy="{n(want - at)}"' if want != at else ""
        at = want
        s += f'<tspan class="{"m" if italic else "r"}{" s" if to else ""}"{move}>{t}</tspan>'
    return s, at


def text(x, y, s, c="ts", mid=False):
    """$...$ is a formula."""
    parts, at = [], 0
    for i, p in enumerate(s.split("$")):
        if i % 2:
            p, at = m(p)
        elif at and p:   # back to the line after a subscript or a power
            p, at = f'<tspan dy="{n(-at)}">{p}</tspan>', 0
        parts.append(p)
    s = "".join(parts)
    add(f'<text class="{c}{" c" if mid else ""}" x="{n(x)}" y="{n(y)}">{s}</text>')


def outline(rx=15, ry=18, points=54):
    p = []
    for i in range(points):
        a = 2 * math.pi * i / points
        notch = sum(math.exp(-((math.remainder(a - t, 2 * math.pi)) / .11) ** 2) for t in (math.pi / 2, -math.pi / 2))
        r = 1 + .018 * math.cos(13 * a + .6) + .014 * math.cos(19 * a + 1.9) - .07 * notch
        p.append(f"{n(rx * r * math.cos(a))} {n(ry * r * math.sin(a))}")
    return "M" + "L".join(p) + "Z"


def panel(y, h):
    add(f'<rect x="12" y="{y}" width="656" height="{h}" rx="12" style="fill:var(--surface-1);stroke:var(--border)"/>')


def arrow(d):
    add(f'<path class="arr" d="{d}" marker-end="url(#tip)"/>')


def card(kind, x, y, w, h, *lines, fixed=False):
    """A box with centred lines; the first is a formula in the box's colour."""
    dash = ' style="stroke-dasharray:4 3"' if fixed else ""
    add(f'<g class="c-{kind}"><rect x="{x}" y="{y}" width="{w}" height="{h}" rx="8"{dash}/>')
    top = y + (h - 17 * len(lines)) / 2 + 13
    for i, s in enumerate(lines):
        text(x + w / 2, top + 17 * i, s, "t" if "$" in s and i == 0 else "ts", True)
    add("</g>")


def strip(x, y, w, h, colour, cells=8):
    """A vector."""
    lines = "".join(f"M{x} {n(y + h * i / cells)}h{w}" for i in range(1, cells)) if h > w else "".join(f"M{n(x + w * i / cells)} {y}v{h}" for i in range(1, cells))
    add(f'<path d="M{x} {y}h{w}v{h}h-{w}z{lines}" fill="{colour}" fill-opacity=".25" stroke="{colour}"/>')


add('<defs><marker id="tip" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M2 1L8 5L2 9" fill="none" stroke="context-stroke" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"/></marker>')
add(f'<g id="A" stroke="currentColor" stroke-linejoin="round"><path fill="currentColor" fill-opacity=".14" vector-effect="non-scaling-stroke" stroke-width="1.4" d="{outline()}"/><path fill="none" vector-effect="non-scaling-stroke" d="M0-16.6V-9M0 9V16.6"/><path fill="none" d="M-3.8-5Q-1.4-1-4.6 4M3.8-5Q1.4-1 4.6 4" stroke-width="2.2" stroke-linecap="round"/></g></defs>')

# ---- encoders and InfoNCE
panel(14, 316)
text(28, 41, "Two encoders and the usual InfoNCE", "th")
text(28, 59, "one batch: 32 people; their T1 and FLAIR scans are moved separately")
x = 440
for kind in ("blue", "amber"):
    add(f'<rect class="c-{kind}" x="{x}" y="31" width="12" height="12" rx="3"/>')
    x += 15
for kind, s, w in (("purple", "trained", 58), ("gray", "fixed", 46), ("coral", "loss", 0)):
    add(f'<rect class="c-{kind}" x="{x}" y="31" width="12" height="12" rx="3"' + (' style="stroke-dasharray:3 2"' if kind == "gray" else "") + "/>")
    text(x + 17, 41, s)
    x += w + 17
A, B = 134, 226
for y, k, colour, kind in ((A, "T1", T1, "blue"), (B, "FLAIR", FLAIR, "amber")):
    add(f'<use href="#A" transform="translate(46 {y})scale(1.2)" color="{colour}"/>')
    text(46, y + 38, f'$x_{{{k}}}$', "t", True)
    arrow(f"M70 {y}H127")
    text(97, y - 8, "move", mid=True)
    text(98, y + 17, "±3 mm, ±3°", mid=True)
    add(f'<g class="c-{kind}">' + "".join(f'<rect x="{c - w / 2:g}" y="{y - h / 2:g}" width="{w}" height="{h}" rx="2"/>' for c, w, h in ((141, 5, 60), (166, 8, 48), (192, 12, 37), (221, 16, 28), (252, 16, 20))) + "</g>")
    arrow(f"M265 {y}H302")
    text(283, y - 8, "linear", mid=True)
    strip(307, y - 28, 14, 56, colour)
    text(314, y + 45, f'$z_{{{k}}}$', "t", True)
    arrow(f"M326 {y}H386")
    text(356, y - 8, "z-score", mid=True)
    text(356, y + 17, "over batch", mid=True)
    strip(391, y - 28, 14, 56, colour)
    text(398, y + 45, f'$ẑ_{{{k}}}$', "t", True)
text(128, A - 52, '$f_m$: 4 × Conv3d (kernel 4, stride 2) + GELU, then linear')
for c, a, b in ((102, "channels", "voxels"), (141, "1", "96³"), (166, "16", "48³"), (192, "32", "24³"), (221, "64", "12³"), (252, "64", "6³")):
    text(c, A - 35, a, mid=True)
    text(c, A + 45, b, mid=True)
text(186, B + 45, "same layers and start, own weights", mid=True)
M, S = (520, 78), 14
add(f'<path d="M{M[0]} {M[1]}h{8 * S}v{8 * S}h-{8 * S}z' + "".join(f"M{M[0] + S * i} {M[1]}v{8 * S}M{M[0]} {M[1] + S * i}h{8 * S}" for i in range(1, 8)) + '" fill="none" style="stroke:var(--border)"/>')
add('<g class="c-green">' + "".join(f'<rect x="{M[0] + S * i}" y="{M[1] + S * i}" width="{S}" height="{S}"/>' for i in range(8)) + "</g>")
text(576, 70, "$S$, 32 × 32", mid=True)
arrow(f"M410 {A}H514")
text(460, A - 8, "rows", mid=True)
arrow(f"M410 {B}H549Q556 {B} 556 {B - 7}V196")
text(480, B - 8, "columns", mid=True)
arrow("M626 192V207")
card("coral", 590, 211, 70, 30, '$ℒ_{NCE}$')
text(28, 298, '$S_{ij} = "cos"(ẑ_{T1,i}, ẑ_{FLAIR,j}) / τ$ with $τ$ = 0.1, taken from the codes themselves (no projection head)')
text(28, 316, '$ℒ_{NCE}$ = cross-entropy over the rows + over the columns of $S$; the right answer is the diagonal, $i = j$')

# ---- the extra task
P = 342
panel(P, 408)
text(28, P + 27, "Extra task: predict the detail that both scans show", "th")
text(28, P + 45, "for each scan by itself, $m$ = T1 or FLAIR")
text(190, P + 76, "Target, fixed before training", "th", True)
text(532, P + 76, "Prediction, trained", "th", True)
add(f'<use href="#A" transform="translate(96 {P + 102})scale(.8)" color="{GRAY}"/>')
text(116, P + 106, "$x̃_m$, the moved scan that $f_m$ sees")
arrow(f"M190 {P + 116}V{P + 131}")
card("gray", 28, P + 135, 324, 84, '$|∇(G_σ ∗ x̃_m)|$,  $|Δ(G_σ ∗ x̃_m)|$  and  $x̃_m$', "$σ$ = 1.4, 2.8 and 5.6 mm, so seven maps:", "edges, blobs and plain brightness", "averaged nearby (5 mm), 4 mm grid: ≈160,000 numbers", fixed=True)
arrow(f"M190 {P + 219}V{P + 234}")
card("gray", 28, P + 238, 324, 46, "z-score over 1,121 people, cut at ±5", "PCA: first 256 components, each at spread 1", fixed=True)
arrow(f"M190 {P + 284}V{P + 306}")
text(200, P + 299, '$t_m ∈ ℝ^{256}$, this scan\'s detail')
card("gray", 28, P + 310, 324, 84, '$y_m = A_m t_m + b_m$', "the other scan's $t$, as guessed from this scan's $t$:", "ridge regression, fitted once on 1,121 pairs,", "then scaled to spread 1", fixed=True)
strip(476, P + 92, 112, 14, BOTH, 16)
text(532, P + 122, '$ẑ_m ∈ ℝ^{512}$, from above', mid=True)
arrow(f"M532 {P + 130}V{P + 166}")
card("purple", 412, P + 170, 240, 54, '$ŷ_m = W_m ẑ_m + c_m$', "one linear layer, starts at zero")
arrow(f"M532 {P + 224}V{P + 306}")
text(542, P + 269, '$ŷ_m ∈ ℝ^{256}$')
card("coral", 412, P + 310, 240, 84, '$ℒ_m = "mean"(ŷ_m − y_m)^2$', "over 32 people × 256 numbers")
arrow(f"M352 {P + 352}H407")
text(380, P + 337, "$y_m$", "t", True)
text(380, P + 370, "no grad", mid=True)
add(f'<path class="arr" d="M373 {P + 357}l4-10M379 {P + 357}l4-10"/>')

# ---- total loss
Q = 762
panel(Q, 138)
text(340, Q + 32, '$ℒ = ℒ_{NCE} + 4 (ℒ_{T1} + ℒ_{FLAIR})$', "t big", True)
for i, s in enumerate(('<tspan class="b">Gradient</tspan> goes into $f_{T1}$, $f_{FLAIR}$, $W_{T1}$, $W_{FLAIR}$ (and $c$) only. The filters, PCA and $A_m$ never change.',
                       '<tspan class="b">Batch:</tspan> one person and the 31 people whose codes are nearest, looked up again every 500 steps.',
                       '<tspan class="b">Optimiser:</tspan> AdamW, learning rate 10⁻⁴, weight decay .01, gradient norm cut at 2, 20,000 steps.',
                       '<tspan class="b">Kept:</tspan> $f_{T1}$ and $f_{FLAIR}$, so $z_m$ with 512 numbers a scan. $W_m$, $A_m$ and $t_m$ are thrown away.')):
    text(28, Q + 62 + 20 * i, s)

LABEL = ("Technical diagram of the shared detail network: two separate 3D encoders, InfoNCE between their z-scored codes of 512 numbers, and for each scan a linear layer that predicts 256 fixed target numbers "
         "(seven filter maps, z-score, principal components, ridge regression to the other scan's components). Loss: InfoNCE plus 4 times the two mean squared errors.")
body = "\n".join(out)
FONT = ".c{text-anchor:middle}.m,.r{font-family:'Latin Modern Roman','LM Roman 10','Latin Modern Math','STIX Two Text',Cambria,'Times New Roman',serif;font-size:1.18em}.m{font-style:italic}.s{font-size:.85em}.b{font-weight:600}.big{font-size:17px}"
(HERE / "ml_widget.svg").write_text(f'<svg viewBox="0 0 {W} {H}" width="100%" role="img" aria-label="{LABEL}">\n<style>{FONT}</style>\n{body}\n</svg>\n')


def css(dark):
    shade = {"blue": ("#E6F1FB", "#185FA5", "#0C447C", "#85B7EB", "#B5D4F4"), "amber": ("#FAEEDA", "#854F0B", "#633806", "#EF9F27", "#FAC775"), "purple": ("#EEEDFE", "#534AB7", "#3C3489", "#AFA9EC", "#CECBF6"),
             "green": ("#EAF3DE", "#3B6D11", "#27500A", "#97C459", "#C0DD97"), "gray": ("#F1EFE8", "#5F5E5A", "#444441", "#B4B2A9", "#D3D1C7"), "coral": ("#FAECE7", "#993C1D", "#712B13", "#F0997B", "#F5C4B3")}
    s = [":root{--surface-1:%s;--border:%s}" % (("#262624", "#4a4945") if dark else ("#FAFAF8", "#D3D1C7")),
         "text{font-family:'Liberation Sans',Arial,Helvetica,sans-serif}",
         ".t,.th{font-size:14px;fill:%s}.th{font-weight:%s}.ts{font-size:12px;fill:%s}" % (("#F1EFE8", 600, "#B4B2A9") if dark else ("#222220", 600, "#55544F")),
         ".arr{fill:none;stroke:%s;stroke-width:1.5px}" % ("#B4B2A9" if dark else "#5F5E5A")]
    for k, (pale, strong, ink, light, lightest) in shade.items():
        fill, stroke, word = (ink, light, lightest) if dark else (pale, strong, ink)
        s.append(f"rect.c-{k},.c-{k}>rect{{fill:{fill};stroke:{stroke}}}.c-{k}>text{{fill:{word}}}")
    return "".join(s) + FONT


for dark, name in ((False, "ml.svg"), (True, "ml_dark.svg")):
    (HERE / name).write_text(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" aria-label="{LABEL}"><style>{css(dark)}</style><rect width="{W}" height="{H}" fill="{"#1a1a19" if dark else "#ffffff"}"/>\n{body}\n</svg>\n')
