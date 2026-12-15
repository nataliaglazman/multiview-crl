"""Second split of HANDOFF.md (15 Dec 2026): move the stage-claim list and older section 8 rows out, verbatim.

HANDOFF.md had grown back to ~169 KB after the 10 Dec split (see HANDOFF_SPLIT_PROPOSAL.md), past what a session can
read in one go. Two parts were most of it:

- section 2's stage-number claims (one ~37 KB bullet) -> STAGES_CLAIMED.md, one claim per entry, newest first;
- section 8's verdict rows for stages below 200 that sections 1 and 4 do not cite -> HANDOFF_verdicts.md, same order.

Nothing is reworded. The claims are only re-wrapped (line breaks inside the bullet become single spaces, and the text
is cut into one entry per claim); the check compares them with all whitespace collapsed. Moved rows are byte-identical.
The file as it stood is kept byte for byte in HANDOFF_archive_20261215.md.

    python split_handoff_20261215.py              # dry run: prints sizes, the sha256 to pass, writes nothing
    python split_handoff_20261215.py --apply SHA  # refuses unless HANDOFF.md still has that sha256
"""

import hashlib
import pathlib
import re
import sys

HERE = pathlib.Path(__file__).resolve().parent
HANDOFF = HERE / "HANDOFF.md"
ARCHIVE = HERE / "HANDOFF_archive_20261215.md"
VERDICTS = HERE / "HANDOFF_verdicts.md"
CLAIMS = HERE / "STAGES_CLAIMED.md"
MIN_KEPT_STAGE = 200

CLAIM_ANCHOR = "agree stage numbers before using one (the next free number is "
CLAIM_END = "decides. 95 is this session's causal benchmark of the charted codes."
CLAIM_SPLIT = re.compile(r"(?<=\.) (?=\d{2,3}[a-z]?(?: and (?:its extension )?\d{2,3}[a-z]?)? (?:is|are) )")

HEADER_EDITS = [
    (
        "  setup, the findings the paper rests on, the theory's outline, every stage's one-line verdict (section 8), next\n"
        "  steps and what was dropped.\n",
        "  setup, the findings the paper rests on, the theory's outline, the one-line verdicts of recent stages and of the\n"
        "  stages the findings cite (section 8), next steps and what was dropped.\n",
    ),
    (
        "  in `HANDOFF_log.md`.\n",
        "  in `HANDOFF_log.md`.\n"
        "- **Older verdicts and stage claims.** Section 8's rows for other stages below 200 are in `HANDOFF_verdicts.md`;\n"
        "  who claimed each stage number, when and on what request is in `STAGES_CLAIMED.md`. Both moved verbatim on\n"
        "  15 Dec 2026, when this file had grown back to 169 KB; the file as it stood is `HANDOFF_archive_20261215.md`.\n",
    ),
    (
        "  stands in the notes. Dated entries go at the end of `HANDOFF_log.md`. No stage detail goes in this file.\n",
        "  stands in the notes. Dated entries go at the end of `HANDOFF_log.md`. No stage detail goes in this file.\n"
        "- **Keep this file under 80 KB** (`wc -c HANDOFF.md`) so a session can read it in one go. Past that, move section\n"
        "  8's oldest rows that sections 1 and 4 do not cite, verbatim, to the top of `HANDOFF_verdicts.md`'s table.\n",
    ),
]

SECTION8_HEAD = "## 8. Recent stages at a glance\n\n"
SECTION8_NOTE = (
    "Rows for stages 200 on and for the stages sections 1 and 4 cite. The rest (15 Dec 2026) are in\n"
    "`HANDOFF_verdicts.md`; a correction to one of those changes its row there.\n\n"
)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def norm(text):
    return " ".join(text.split())


def stage_number(row):
    m = re.match(r"\| (\d+)", row)
    return int(m.group(1)) if m else None


def section(lines, start, stop):
    i = next(n for n, line in enumerate(lines) if line.startswith(start))
    j = next(n for n, line in enumerate(lines) if line.startswith(stop))
    return i, j


def build(original):
    text = original.decode("utf-8")
    lines = text.splitlines(keepends=True)

    # Stages cited in sections 1 and 4 keep their rows.
    cited = set()
    for start, stop in (("## 1.", "## 2."), ("## 4.", "## 5.")):
        i, j = section(lines, start, stop)
        for m in re.finditer(r"(?i)stages? \d+[a-z]?(?:(?: and |, | to |–)\d+[a-z]?)*", "".join(lines[i:j])):
            cited.update(int(n) for n in re.findall(r"\d+", m.group(0)))

    # Section 2's claims.
    a = next(n for n, line in enumerate(lines) if CLAIM_ANCHOR in line)
    b = next(n for n, line in enumerate(lines) if CLAIM_END in line)
    assert a < b and lines[b].rstrip("\n").endswith(CLAIM_END), "claim list boundaries moved"
    first = lines[a]
    cut = first.index(")", first.index(CLAIM_ANCHOR)) + 2  # after "(the next free number is N)."
    next_free = re.search(r"next free number is (\d+)", first).group(1)
    claims_raw = first[cut:].lstrip(" ") + "".join(lines[a + 1 : b + 1])
    entries = CLAIM_SPLIT.split(norm(claims_raw))
    kept_first = (
        first[:cut].rstrip()
        + " Each claim (whose, what, when, the user's words, where it writes)\n"
        "  goes at the top of `STAGES_CLAIMED.md`; raise the next free number here in the same edit.\n"
    )

    # Section 8's rows.
    i8, j8 = section(lines, "## 8.", "## 9.")
    rows = [n for n in range(i8, j8) if lines[n].startswith("| ") and not lines[n].startswith("| stage |")]
    moved = [n for n in rows if not (stage_number(lines[n]) or 0) >= MIN_KEPT_STAGE and stage_number(lines[n]) not in cited]
    moved_set = set(moved)

    out = []
    for n, line in enumerate(lines):
        if n == a:
            out.append(kept_first)
        elif a < n <= b or n in moved_set:
            continue
        else:
            out.append(line)
    new = "".join(out)
    assert new.count(SECTION8_HEAD) == 1
    new = new.replace(SECTION8_HEAD, SECTION8_HEAD + SECTION8_NOTE)
    for old, rep in HEADER_EDITS:
        assert new.count(old) == 1, f"header text not found once: {old[:60]!r}"
        new = new.replace(old, rep)

    table_head = "| stage | question | verdict | item |\n|---|---|---|---|\n"
    verdicts = (
        "# Older stage verdicts (moved from HANDOFF.md section 8 on 15 Dec 2026)\n\n"
        "Section 8's rows for stages below 200 that HANDOFF.md's findings (sections 1 and 4) do not cite, moved\n"
        "verbatim and in their order there. Recent and cited stages' rows stay in `HANDOFF.md`. A correction to a row\n"
        "here changes it here, and marks the withdrawn sentence where it stands in the stage's `NOTES.md`. When\n"
        "HANDOFF.md passes 80 KB, its oldest uncited rows move to the top of this table.\n\n" + table_head + "".join(lines[n] for n in moved)
    )
    claims = (
        "# Stage-number claims (moved from HANDOFF.md section 2 on 15 Dec 2026)\n\n"
        f"Who claimed each stage number, when, on what request and where it writes. Newest first. The next free number\n"
        f"is kept in `HANDOFF.md` section 2 (it was {next_free} at the move). To claim one: add an item at the top of\n"
        "this list and raise the number in `HANDOFF.md` in the same edit. The text moved verbatim; only line breaks\n"
        "inside the old paragraph became spaces, and it was cut into one item per claim.\n\n"
        + "".join(f"- {e}\n" for e in entries)
    )
    return new, verdicts, claims, dict(cited=sorted(cited), entries=entries, moved=moved, rows=rows, claims_raw=claims_raw, lines=lines)


def verify(original, new, verdicts, claims, info):
    lines = info["lines"]
    for n in info["moved"]:
        assert lines[n] in verdicts and lines[n] not in new, f"row not moved verbatim: {lines[n][:60]!r}"
    for n in set(info["rows"]) - set(info["moved"]):
        assert lines[n] in new, f"kept row lost: {lines[n][:60]!r}"
    assert norm(" ".join(info["entries"])) == norm(info["claims_raw"]), "claims changed beyond whitespace"
    for e in info["entries"]:
        assert f"- {e}\n" in claims
    # Every original line is either in the new HANDOFF unchanged, or accounted for by a move or a listed edit.
    new_lines = set(new.splitlines(keepends=True))
    moved_lines = {lines[n] for n in info["moved"]}
    for n, line in enumerate(lines):
        if line in new_lines or line in moved_lines or CLAIM_ANCHOR in line or norm(line) in norm(info["claims_raw"]):
            continue
        assert any(line in old for old, _ in HEADER_EDITS), f"line {n + 1} unaccounted for: {line[:80]!r}"


def main(argv):
    original = HANDOFF.read_bytes()
    new, verdicts, claims, info = build(original)
    verify(original, new, verdicts, claims, info)
    print(f"HANDOFF.md now      {len(original):>8,} bytes  sha256 {sha(original)}")
    print(f"HANDOFF.md after    {len(new.encode()):>8,} bytes")
    print(f"HANDOFF_verdicts.md {len(verdicts.encode()):>8,} bytes  {len(info['moved'])} of {len(info['rows'])} rows moved")
    print(f"STAGES_CLAIMED.md   {len(claims.encode()):>8,} bytes  {len(info['entries'])} claims")
    print("stages cited in sections 1 and 4 (rows kept):", " ".join(map(str, info["cited"])))
    if len(argv) < 2 or argv[0] != "--apply":
        print("dry run: nothing written")
        return 0
    if sha(original) != argv[1]:
        print("HANDOFF.md changed since the dry run: nothing written; dry-run again", file=sys.stderr)
        return 1
    for path in (ARCHIVE, VERDICTS, CLAIMS):
        assert not path.exists(), f"{path.name} exists already"
    ARCHIVE.write_bytes(original)
    VERDICTS.write_text(verdicts, encoding="utf-8")
    CLAIMS.write_text(claims, encoding="utf-8")
    if sha(HANDOFF.read_bytes()) != argv[1]:  # an edit landed while writing: undo
        for path in (ARCHIVE, VERDICTS, CLAIMS):
            path.unlink()
        print("HANDOFF.md changed while writing: removed what was written", file=sys.stderr)
        return 1
    HANDOFF.write_text(new, encoding="utf-8")
    assert ARCHIVE.read_bytes() == original
    verify(original, HANDOFF.read_text(encoding="utf-8"), VERDICTS.read_text(encoding="utf-8"), CLAIMS.read_text(encoding="utf-8"), info)
    print("applied and re-verified from disk")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
