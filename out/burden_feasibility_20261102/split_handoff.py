"""Split HANDOFF.md into a short file every session can read whole, plus each stage's notes in its own folder.

Proposed 10 Dec 2026 in HANDOFF_SPLIT_PROPOSAL.md (the user agreed). Text moves verbatim and is never reworded:

  - the header, section 1's opening bullets, its undated notes and the user's decision, sections 2, 3 and 4,
    section 5's outline, and sections 7, 8 and 9 stay in HANDOFF.md;
  - section 1's dated entries go to HANDOFF_log.md, and section 5's checks (S1 onwards) to HANDOFF_checks.md;
  - each section-6 block goes to causal/stageN/NOTES.md, N being the stage number in its header (so 86b joins 86);
  - section 6's own header line and the blank line under it are replaced by an index (the archive keeps them).

    python split_handoff.py plan                  # where each part would go; checks that every line lands once
    python split_handoff.py apply --expect SHA16  # SHA16: the first 16 hex digits plan prints
    python split_handoff.py self-test

`apply` keeps the old file byte for byte as HANDOFF_archive_20261210.md and writes HANDOFF_split_20261210.json (each
old line range and where it went). It re-reads every file it wrote and checks each moved range. It refuses if a target
already exists or if HANDOFF.md changed after `plan`, and it removes what it wrote if anything fails.
"""

import argparse
import hashlib
import json
import os
import re
import sys
import tempfile
import textwrap
from pathlib import Path

DAY = "10 Dec 2026"
MAIN = "HANDOFF.md"
ARCHIVE = "HANDOFF_archive_20261210.md"
LOG = "HANDOFF_log.md"
CHECKS = "HANDOFF_checks.md"
MANIFEST = "HANDOFF_split_20261210.json"
OLD_ARCHIVE = "HANDOFF_archive_20261127.md"
SECTION = re.compile(r"^## (\d+)\. ")
BLOCK = re.compile(r"^### (?:Not scored: )?[Ss]tage (\d+)")
LABEL = re.compile(r"(?:Not scored: )?[^:(]*")
DATED = re.compile(r"^- \*\*\d{1,2} (?:Nov|Dec)\b")
DECISION = re.compile(r"the user's decision")


def split_lines(text):
    """Lines with their newlines; joining them gives the text back exactly."""
    parts = text.split("\n")
    lines = [p + "\n" for p in parts[:-1]]
    if parts[-1]:
        lines.append(parts[-1])
    return lines


def digest(data):
    return hashlib.sha256(data).hexdigest()


def plan(lines):
    """Segments in the old file's order: start, end (0-based, end exclusive), dest (None: replaced), what."""
    starts = [i for i, line in enumerate(lines) if SECTION.match(line)]
    numbers = [int(SECTION.match(lines[i]).group(1)) for i in starts]
    if numbers != list(range(1, 10)):
        raise SystemExit(f"expected sections 1 to 9 in order, found {numbers}")
    span = {n: (s, starts[k + 1] if k + 1 < len(starts) else len(lines)) for k, (n, s) in enumerate(zip(numbers, starts))}
    segs = [dict(start=0, end=starts[0], dest=MAIN, what="header")]

    s, e = span[1]
    first = next((i for i in range(s, e) if DATED.match(lines[i])), None)
    if first is None:
        raise SystemExit("section 1 has no dated entries")
    segs.append(dict(start=s, end=first, dest=MAIN, what="section 1 opening"))
    bullets = [i for i in range(first, e) if lines[i].startswith("- ")]
    for k, b in enumerate(bullets):  # dated entries go to the log; the user's decisions and undated notes stay
        what = ("section 1 decision" if DECISION.search(lines[b]) else
                "section 1 entry" if DATED.match(lines[b]) else "section 1 standing note")
        segs.append(dict(start=b, end=bullets[k + 1] if k + 1 < len(bullets) else e,
                         dest=LOG if what == "section 1 entry" else MAIN, what=what))
    for n in (2, 3, 4):
        segs.append(dict(start=span[n][0], end=span[n][1], dest=MAIN, what=f"section {n}"))

    s, e = span[5]
    first = next((i for i in range(s + 1, e) if lines[i].startswith("- **")), None)
    if first is None:
        raise SystemExit("section 5 has no checks")
    segs.append(dict(start=s, end=first, dest=MAIN, what="section 5 outline"))
    segs.append(dict(start=first, end=e, dest=CHECKS, what="section 5 checks"))

    s, e = span[6]
    blocks = [i for i in range(s, e) if lines[i].startswith("### ")]
    if not blocks:
        raise SystemExit("section 6 has no blocks")
    segs.append(dict(start=s, end=blocks[0], dest=None, what="section 6 header"))
    for k, b in enumerate(blocks):
        m = BLOCK.match(lines[b])
        if not m:
            raise SystemExit(f"line {b + 1}: a section-6 block without a stage number: {lines[b][:80]!r}")
        segs.append(dict(start=b, end=blocks[k + 1] if k + 1 < len(blocks) else e,
                         dest=f"causal/stage{int(m.group(1))}/NOTES.md", stage=int(m.group(1)),
                         what=LABEL.match(lines[b][4:]).group(0).strip()))
    for n in (7, 8, 9):
        segs.append(dict(start=span[n][0], end=span[n][1], dest=MAIN, what=f"section {n}"))

    at = 0
    for g in segs:
        if g["start"] != at or g["end"] <= g["start"]:
            raise SystemExit(f"segments do not tile the file at line {at + 1}: {g}")
        at = g["end"]
    if at != len(lines):
        raise SystemExit("segments stop before the end of the file")
    return segs


def ranges(segs):
    """'lines 22–164 and 182–916' for segments (1-based, inclusive), merging adjacent ones."""
    out = []
    for g in segs:
        if out and out[-1][1] == g["start"]:
            out[-1][1] = g["end"]
        else:
            out.append([g["start"], g["end"]])
    parts = [f"{a + 1}–{b}" for a, b in out]
    return "lines " + (", ".join(parts[:-1]) + " and " + parts[-1] if len(parts) > 1 else parts[0])


def megabytes(n):
    return f"{n / 1e6:.2f} MB"


def layout_text(size):
    return f"""\
**Since {DAY} this file is short.** At {megabytes(size)} it had grown past what a session can read whole, so it was
split. Nothing was reworded: each part moved verbatim. The file as it stood is kept byte for byte in
`{ARCHIVE}` (a record; do not edit it), and `{MANIFEST}` lists where each of
its line ranges went.

- **Read this file whole before working.** It holds the goal, how we work (section 2, with the stage-number list),
  setup, the findings the paper rests on, the theory's outline, every stage's one-line verdict (section 8), next
  steps and what was dropped.
- **A stage's rules and readings** are in `causal/stageN/NOTES.md` (section 6 lists the exceptions). Read the notes of
  every stage you work on or cite.
- **The theory checks** (S1 onwards) are in `{CHECKS}`; **the dated log** (section 1's entries until {DAY}) is
  in `{LOG}`.
- **Where to write.** A stage's rules and readings go in its `NOTES.md`, rules before results as before. Its verdict
  goes in section 8 and is kept current: a correction changes the row too, and marks the withdrawn sentence where it
  stands in the notes. Dated entries go at the end of `{LOG}`. No stage detail goes in this file.

"""


LOG_POINTER = f"""\
- **The dated log** of what happened when (this section's entries until {DAY}) is in `{LOG}`. New
  entries go at its end.

"""

CHECKS_POINTER = f"""\
- **The theory checks** (S1 onwards), each with its rules (written before its results) and readings, are in
  `{CHECKS}`. New checks go at its end.

"""


def wrap(text, indent=""):
    return textwrap.fill(text, 118, subsequent_indent=indent, break_long_words=False, break_on_hyphens=False)


def index_text(segs, root):
    notes = [g for g in segs if g["dest"] and g["dest"].startswith("causal/")]
    stages = sorted({g["stage"] for g in notes})
    main = [s for s in stages if any(g["stage"] == s and g["what"] == f"Stage {s}" for g in notes)]
    extras = [g for g in notes if g["what"] != f"Stage {g['stage']}"]
    made = sorted({g["stage"] for g in notes if not (root / g["dest"]).parent.is_dir()})
    bullets = [f"- Each stage's rules (written before its results) and readings are in `causal/stageN/NOTES.md`, for "
               f"stages {main[0]} to {main[-1]}. A new stage's rules go in its own `NOTES.md` before its results, as "
               "before. Its verdict goes in section 8."]
    if extras:
        bullets.append("- In the file of the stage they belong to: "
                       + "; ".join(f"{g['what']} (`causal/stage{g['stage']}/NOTES.md`)" for g in extras) + ".")
    if made:
        bullets.append("- Folders made for the notes alone: " + ", ".join(f"`causal/stage{s}`" for s in made) + ".")
    bullets.append(f"- Stages before {main[0]}: section 9 of `{OLD_ARCHIVE}`.")
    return f"## 6. Stage notes (moved out of this file on {DAY})\n\n" + "\n".join(wrap(b, "  ") for b in bullets) + "\n\n"


def header(title, source, segs):
    return f"# {title}\n\n" + wrap(f"Moved verbatim from {source} of `{MAIN}` on {DAY} ({ranges(segs)} of `{ARCHIVE}`).") + "\n"


class Dest:
    def __init__(self, text=""):
        self.lines = split_lines(text)

    def add(self, text):
        self.lines += split_lines(text)

    def take(self, seg, lines):
        seg["dest_line"] = len(self.lines)
        self.lines += lines[seg["start"]:seg["end"]]


def build(lines, segs, root, size):
    """Every file's new text, by path relative to root."""
    groups = {}
    for g in segs:
        groups.setdefault(g["dest"], []).append(g)
    files = {MAIN: Dest()}
    files[LOG] = Dest(header(f"Burden feasibility: the dated log (section 1 of {MAIN} until {DAY})", "section 1",
                             groups[LOG])
                      + "Entries are in the order they stood, which is not strictly by date. New entries go at the end.\n\n")
    files[CHECKS] = Dest(header("Burden feasibility: the theory checks (section 5 of HANDOFF.md)", "section 5",
                                groups[CHECKS])
                         + f"The theory's outline stays in section 5 of `{MAIN}`. New checks go at the end.\n\n")
    for path, gs in groups.items():
        if path and path.startswith("causal/"):
            stage = gs[0]["stage"]
            labels = ", ".join(g["what"] for g in gs)
            files[path] = Dest(header(f"Stage {stage}: rules and readings", "section 6", gs)
                               + ("" if len(gs) == 1 else wrap(f"It holds {labels}.") + "\n")
                               + wrap("Rules are written here before results, as before. A correction is added with its "
                                      "date, the sentence it withdraws is marked where it stands, and the stage's row in "
                                      f"section 8 of `{MAIN}` changes with it.") + "\n\n")
    main = files[MAIN]
    for g in segs:
        if g["what"] == "section 2":
            main.add(LOG_POINTER)
        if g["dest"] is None:
            main.add(index_text(segs, root))
            continue
        files[g["dest"]].take(g, lines)
        if g["what"] == "header":
            main.add(layout_text(size))
        elif g["what"] == "section 5 outline":
            main.add(CHECKS_POINTER)
    return {path: "".join(d.lines) for path, d in files.items()}


def check_moved(root, lines, segs):
    """Each moved range sits verbatim where the segment says, in the file on disk."""
    cache = {}
    for g in segs:
        if g["dest"] is None:
            continue
        if g["dest"] not in cache:
            cache[g["dest"]] = split_lines((root / g["dest"]).read_text(encoding="utf-8"))
        n = g["end"] - g["start"]
        if cache[g["dest"]][g["dest_line"]:g["dest_line"] + n] != lines[g["start"]:g["end"]]:
            raise RuntimeError(f"old lines {g['start'] + 1}–{g['end']} are not where expected in {g['dest']}")


def manifest(data, lines, segs):
    return {
        "made": DAY,
        "source": MAIN,
        "source_sha256": digest(data),
        "source_lines": len(lines),
        "archive": ARCHIVE,
        "segments": [
            {"old_lines": [g["start"] + 1, g["end"]], "what": g["what"], "dest": g["dest"],
             "dest_lines": None if g["dest"] is None else [g["dest_line"] + 1, g["dest_line"] + g["end"] - g["start"]],
             "sha256": digest("".join(lines[g["start"]:g["end"]]).encode("utf-8"))[:16]}
            for g in segs],
    }


def load(root):
    data = (root / MAIN).read_bytes()
    lines = split_lines(data.decode("utf-8"))
    return data, lines, plan(lines)


def show_plan(root):
    data, lines, segs = load(root)
    files = build(lines, segs, root, len(data))
    print(f"{MAIN} now: {len(data):,} bytes, {len(lines):,} lines, sha256 {digest(data)[:16]}")
    for path in (MAIN, LOG, CHECKS):
        text = files[path]
        print(f"  {path:22s} {len(text.encode()):>9,} bytes {text.count(chr(10)):>6,} lines")
    notes = {p: t for p, t in files.items() if p.startswith("causal/")}
    sizes = sorted(((len(t.encode()), p) for p, t in notes.items()), reverse=True)
    print(f"  stage notes: {len(notes)} files, {sum(s for s, _ in sizes):,} bytes; largest "
          + ", ".join(f"{p.split('/')[1]} {s // 1000} KB" for s, p in sizes[:4]))
    for g in segs:
        if g["dest"] and g["dest"].startswith("causal/") and g["what"] != f"Stage {g['stage']}":
            print(f"  joins its stage's file: {g['what']!r} -> {g['dest']}")
    made = sorted({str(Path(p).parent) for p in notes if not (root / p).parent.is_dir()})
    print(f"  new folders: {', '.join(made) or 'none'}")
    for g in segs:
        if g["what"] in ("section 1 decision", "section 1 standing note"):
            print(f"  stays in {MAIN}: old lines {g['start'] + 1}–{g['end']}: {lines[g['start']][:90].rstrip()}")
        if g["dest"] is None:
            print(f"  replaced by the index: " + " | ".join(l.rstrip() for l in lines[g["start"]:g["end"]]))
    clash = [p for p in [ARCHIVE, MANIFEST, *files] if p != MAIN and (root / p).exists()]
    if clash:
        print(f"  BLOCKED: already exist: {clash}")
    print(f"apply with: python {Path(__file__).name} apply --expect {digest(data)[:16]}")


def apply(root, expect, _before_replace=None):
    data, lines, segs = load(root)
    if not digest(data).startswith(expect) or len(expect) < 12:
        raise SystemExit(f"{MAIN} is not the planned file (sha256 {digest(data)[:16]}, expected {expect}); plan again")
    files = build(lines, segs, root, len(data))
    targets = [ARCHIVE] + [p for p in files if p != MAIN] + [MANIFEST]
    clash = [p for p in targets if (root / p).exists()]
    if clash:
        raise SystemExit(f"refusing: already exist: {clash}")
    made_files, made_dirs = [], []
    src = root / MAIN
    tmp = root / (MAIN + ".split-tmp")
    try:
        for path in targets:
            target = root / path
            if not target.parent.is_dir():
                target.parent.mkdir(parents=True)
                made_dirs.append(target.parent)
            if path == ARCHIVE:
                body = data
            elif path == MANIFEST:
                body = (json.dumps(manifest(data, lines, segs), indent=1, ensure_ascii=False) + "\n").encode("utf-8")
            else:
                body = files[path].encode("utf-8")
            with open(target, "xb") as f:
                made_files.append(target)
                f.write(body)
        if _before_replace:
            _before_replace()
        if src.read_bytes() != data:
            raise RuntimeError(f"{MAIN} changed while splitting; nothing replaced")
        tmp.write_bytes(files[MAIN].encode("utf-8"))
        os.replace(tmp, src)
        made_files.append(None)  # marks: HANDOFF.md replaced
        if (root / ARCHIVE).read_bytes() != data:
            raise RuntimeError("the archive is not the old file")
        check_moved(root, lines, segs)
    except BaseException:
        if None in made_files:
            restore = root / (MAIN + ".restore-tmp")
            restore.write_bytes(data)
            os.replace(restore, src)
        tmp.unlink(missing_ok=True)
        for f in reversed([f for f in made_files if f is not None]):
            f.unlink(missing_ok=True)
        for d in reversed(made_dirs):
            try:
                d.rmdir()
            except OSError:
                pass
        raise
    new = src.read_bytes()
    print(f"split done: {MAIN} {len(data):,} -> {len(new):,} bytes; {len(targets) - 1} files written "
          f"({len([p for p in files if p.startswith('causal/')])} stage notes); every moved range checked in place")


SAMPLE = """\
# Title

Intro.

## 1. Where things stand

- **The paper.** framing
  continued.
- **1 Dec, 10:00:** entry one
  more.
- **2 Dec, about 11:25: the user's decision on X.** keep me
  - sub
- **3 Dec, 12:00:** entry two
- **Paper draft:** a standing note

## 2. How we work with the user

- rules

## 3. Setup

### Data

- data

## 4. Findings the paper rests on

1. finding

## 5. Theory (draft)

- outline one
- **Check S1** (rules)
  body

## 6. Running now (rules fixed before the runs)

### Stage 85: first
- a
### Stage 86: second (rules)
- b
### Stage 86b: sub
- c
### Not scored: stage 79 (note)
- d

## 7. Next steps (proposed)

1. next

## 8. Recent stages at a glance

| stage | question | verdict | item |

## 9. Tried and dropped

- dropped
"""


def self_test():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / MAIN).write_text(SAMPLE)
        (root / "causal/stage85").mkdir(parents=True)
        data, lines, segs = load(root)
        dest = {g["what"]: g["dest"] for g in segs}
        assert dest["section 1 decision"] == MAIN and dest["section 5 checks"] == CHECKS
        assert dest["Stage 86b"] == dest["Stage 86"] == "causal/stage86/NOTES.md"
        assert dest["Not scored: stage 79"] == "causal/stage79/NOTES.md"
        assert [g["dest"] for g in segs if g["what"] == "section 1 entry"] == [LOG, LOG]
        assert dest["section 1 standing note"] == MAIN

        # a changed file is refused and nothing is written
        try:
            apply(root, "0" * 16)
            raise AssertionError("a wrong sha was accepted")
        except SystemExit:
            pass
        assert sorted(p.name for p in root.iterdir()) == ["HANDOFF.md", "causal"]

        # a change during the split rolls everything back
        def meddle():
            (root / MAIN).write_text(SAMPLE + "late edit\n")
        try:
            apply(root, digest(data)[:16], _before_replace=meddle)
            raise AssertionError("a change during the split went unnoticed")
        except RuntimeError:
            pass
        assert sorted(p.name for p in root.iterdir()) == ["HANDOFF.md", "causal"]
        assert sorted(p.name for p in (root / "causal").iterdir()) == ["stage85"]
        (root / MAIN).write_text(SAMPLE)

        apply(root, digest(data)[:16])
        main = (root / MAIN).read_text()
        log = (root / LOG).read_text()
        assert "keep me" in main and "a standing note" in main and "entry one" not in main
        assert "## 6. Stage notes" in main and "a standing note" not in log
        assert "entry one" in log and "entry two" in log and "keep me" not in log
        assert "Check S1" in (root / CHECKS).read_text() and "Check S1" not in main
        assert "Stage 86b: sub" in (root / "causal/stage86/NOTES.md").read_text()
        assert "Stage 86b (`causal/stage86/NOTES.md`)" in main and "`causal/stage79`" in main
        assert (root / ARCHIVE).read_bytes() == data

        # the manifest rebuilds the old file exactly
        m = json.loads((root / MANIFEST).read_text())
        rebuilt = []
        for g in m["segments"]:
            if g["dest"] is None:
                rebuilt += lines[g["old_lines"][0] - 1:g["old_lines"][1]]
            else:
                d = split_lines((root / g["dest"]).read_text())
                rebuilt += d[g["dest_lines"][0] - 1:g["dest_lines"][1]]
        assert "".join(rebuilt).encode() == data

        # a second run is refused
        try:
            apply(root, digest((root / MAIN).read_bytes())[:16])
            raise AssertionError("a second split was allowed")
        except SystemExit:
            pass
    print("self-test passed")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("action", choices=["plan", "apply", "self-test"])
    p.add_argument("--expect", help="apply: the first 16 hex digits of HANDOFF.md's sha256 that plan printed")
    p.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    a = p.parse_args()
    if a.action == "self-test":
        self_test()
    elif a.action == "plan":
        show_plan(a.root)
    else:
        if not a.expect:
            sys.exit("apply needs --expect")
        apply(a.root, a.expect)


if __name__ == "__main__":
    main()
