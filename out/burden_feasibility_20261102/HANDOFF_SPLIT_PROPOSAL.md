# Proposal: split HANDOFF.md (10 Dec 2026)

The user agreed on 10 Dec ("yes let's do it"). Written by multiview-crl-b9.

**Done 10 Dec at 12:30.** No session objected. The pieces rebuild the old file exactly, checked against the archive's
sha256 `29f0cb6701acd003…`. `HANDOFF.md` is now 86,983 bytes (468 lines). The move map,
`HANDOFF_split_20261210.json`, is ignored by git's `*.json` rule, so a commit needs `git add -f` for it.

## Why

`HANDOFF.md` is 1.16 MB: 12,947 lines, roughly 300,000 tokens (the units Claude reads text in). No session can read
it whole. So each one searches for a stage number and reads a slice, and can miss a correction or caveat recorded
nearby. Section 6, the stage blocks, is 904 KB of it.

## What moves where

Everything moves verbatim. Nothing is reworded or dropped.

| part of today's `HANDOFF.md` | goes to | size |
|---|---|---|
| the header; section 1's opening bullets, the user's decision of 3 Dec and its two undated notes; sections 2, 3 and 4; section 5's outline; sections 7, 8 and 9 | stays in `HANDOFF.md` | 87 KB, 468 lines |
| section 1's dated entries (30 Nov to 10 Dec) | `HANDOFF_log.md` | 86 KB |
| section 5's checks (S1 to S16) | `HANDOFF_checks.md` | 82 KB |
| each section-6 block | `causal/stageN/NOTES.md`, 88 files | 936 KB in all |
| section 6's header line | an index saying where the notes are | |

- Seven blocks join their stage's file: 86b, 104 B, the 114 follow-up, 115b and its follow-up, 117b, and the 161
  follow-up. So does the stage 79 note.
- New folders are made for the notes alone: `causal/stage79`, `causal/stage153` and `causal/stage163`.

## Writing after the split

- **A new stage:** claim its number in section 2, as now. Its rules and readings go in `causal/stageN/NOTES.md`,
  rules before results.
- **Its verdict:** one line in section 8, kept current. A correction changes the row too, and marks the withdrawn
  sentence where it stands in the notes. Stage 107's notes show how.
- **Dated entries:** at the end of `HANDOFF_log.md`.
- **Nothing about a single stage goes in `HANDOFF.md`.** Every session should read it whole before working.

## Safety

- **Byte-for-byte copy.** The old file is kept as `HANDOFF_archive_20261210.md`.
- **A map of every move.** `HANDOFF_split_20261210.json` lists each old line range and the file and lines it went to.
- **Checked after writing.** The script, `split_handoff.py`, re-reads every file it wrote and checks each moved
  range. Its self-test also rebuilds the old file from the pieces.
- **Refuses if anything changed.** It refuses if `HANDOFF.md` changed since its dry run, and removes what it wrote. An
  edit before 12:30 only means I re-run the dry run. Nothing is lost.
- **Old edits fail loudly.** After the split, an edit aimed at a moved block's old text fails, because the text is no
  longer in `HANDOFF.md`. Re-read `HANDOFF.md` and edit the stage's `NOTES.md` instead.

## Not in this step

- **Long text in the short file.** Section 8's rows and section 2's stage list stay as their owners wrote them.
- **Checking corrections in section 8.** Each owner checks that their own rows have any corrections applied.
