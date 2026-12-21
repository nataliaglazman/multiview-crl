"""Reserve stage 282 on the PC without touching the other stages.

Run from the PC's repository root (also works as Python read from stdin).
"""
from pathlib import Path
import re

CLAIM = (
    "- 282 is Codex's scan-only E512 freezing test, formerly numbered 280 on the Mac: "
    "branch stage 267 R's 6,000-step checkpoints (seeds 42, 1, 2), train only the readout, "
    "only the convolutions, or both, with fresh AdamW through 20,000 steps. "
    "Renumbered 20 Dec at the user's request after a collision with the PC's stage 280. "
    "Nine Run:ai jobs authorised. Writes `causal/stage282/` here and `stage282/`, "
    "`adni/stage282/` on Run:ai."
)
ROW = (
    "| 282 | where does scan-only E512 acquire later memorisation? Stage 267 R at 6k, "
    "readout-only, convolutions-only and full fresh-optimiser controls; three seeds; 20k endpoint "
    "| rules and checks in stage282/NOTES.md; renumbered from Mac's 280, nine jobs authorised "
    "| pending |\n"
)


def reserve(root):
    d = Path(root) / "out/burden_feasibility_20261102"
    handoff, claims, log = (d / n for n in ("HANDOFF.md", "STAGES_CLAIMED.md", "HANDOFF_log.md"))
    folder = d / "causal/stage282"
    h, c = handoff.read_text(), claims.read_text()
    if h.count("next free number is 282)") != 1:
        match = re.search(r"next free number is (\d+)", h)
        raise SystemExit("Stage 282 unavailable; next free number: " +
                         (match[1] if match else "unknown"))
    if folder.exists() or re.search(r"(?m)^- 282\b", c) or re.search(r"(?m)^\| 282 \|", h):
        raise SystemExit("Stage 282 already exists or is claimed; refusing to overwrite it")
    first = re.search(r"(?m)^- \d+ ", c)
    if first is None:
        raise SystemExit("Could not find the claims list")
    updated_c = c[:first.start()] + CLAIM + "\n\n" + c[first.start():]
    updated_h = h.replace("next free number is 282)", "next free number is 283)")
    table = "| stage | question | verdict | item |\n|---|---|---|---|\n"
    if updated_h.count(table) != 1:
        raise SystemExit("Could not find the stage table")
    with_row = updated_h.replace(table, table + ROW)
    if len(with_row.encode()) <= 80000:
        updated_h = with_row
    # mkdir is exclusive. If another agent claimed this directory, stop.
    folder.mkdir()
    if handoff.read_text() != h or claims.read_text() != c:
        raise SystemExit("Claims changed concurrently. Stop; inspect the empty stage282 directory.")
    claims.write_text(updated_c)
    handoff.write_text(updated_h)
    with log.open("a") as f:
        f.write("\n- Stage 282 reserved on the PC for Codex's scan-only E512 freezing experiment; "
                "renumbered from the Mac's stage 280 to avoid the collision. User authorised submission.\n")
    print("Stage 282 reserved; next free number 283. No previous stage modified.")
    old_notes = d / "causal/stage280/NOTES.md"
    if old_notes.is_file() and old_notes.read_text().startswith(
        "# Stage 280: which part of scan-only E512 can acquire memorisation?"
    ):
        print("WARNING: the earlier Mac copy appears in stage 280's NOTES.md. "
              "Ask the owner of stage 280 to verify that stage's files before using them.")


if __name__ == "__main__":
    reserve(Path.cwd())
