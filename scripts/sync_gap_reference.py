"""Add the sd-scripts args a gap-analysis table lacks (run after a submodule bump).

For every `## ...` section of kohya_gui_v2/reference/gap-analysis-<tab>.md whose
heading names an entry script (`train_network.py`), diff that script's real
`setup_parser()` dests against the table's rows. Each missing dest becomes a
new `gap candidate` row, `expose-advanced` unless `exclusion()` gives a reason,
and the section's "N args" and "Gap candidates: N" counts are bumped. The
generators then turn the rows into FieldSpecs.

Rows for args that left the parser are reported, not deleted: whether such a row
was a port, a defect or a gap candidate is a call for a person.

The per-section summaries at the foot of each document are not rewritten; the
script prints each section's disposition counts to copy into them.

Run: uv run python scripts/sync_gap_reference.py [--check]
(`--check` writes nothing and exits 1 when a table is out of date.)
"""

import importlib
import os
import re
import sys
from pathlib import Path

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SD_SCRIPTS_DIR = os.path.join(ROOT, "sd-scripts")
sys.path[:0] = [ROOT, os.path.join(ROOT, "scripts")]

from kohya_gui_v2.reference import gap_analysis_path

TABS = [
    "lora",
    "dreambooth",
    "finetune",
    "textual_inversion",
    "leco",
    "anima_lllite",
]

_BLOCK_SWAP_H2D = {
    "block_swap_h2d_only",
    "block_swap_ring_size",
    "use_pinned_memory_for_block_swap",
}
_SECTION_HEADING = re.compile(r"^## (.+)$", re.MULTILINE)
_SCRIPT_IN_HEADING = re.compile(r"`(\w+)\.py`")
_ROW = re.compile(r"^\| `(\w+)` \| ([^|]+?) \| ([^|]+?) \| (.*) \|$")


def exclusion(tab, script, dest):
    """Reason to exclude `dest` from this tab's table, or None to expose it."""
    if dest in _BLOCK_SWAP_H2D:
        if tab == "anima_lllite":
            return (
                "**Anima LLLite backend asserts on blocks_to_swap** (see the "
                "architecture-specific exclude notes), and this option only acts "
                "on top of block swap. Do not expose."
            )
        if tab in ("dreambooth", "finetune"):
            return (
                "H2D-only block swap needs frozen base weights: the full "
                "fine-tune script rejects it (LoRA-only)."
            )
        if script == "sd3_train_network":
            return "`sd3_train_network.py` rejects --block_swap_h2d_only (not supported for SD3)."
    return None


def reference_rows(tab):
    """{script module: [(dest, category, disposition, note), ...]} for a tab.

    A script that backs several architectures (train_network.py for sd15 and
    sd2) has one section each; their rows are concatenated.
    """
    text = Path(gap_analysis_path(tab)).read_text(encoding="utf-8")
    parts = _SECTION_HEADING.split(text)
    result = {}
    for heading, body in zip(parts[1::2], parts[2::2]):
        script = _SCRIPT_IN_HEADING.search(heading)
        if not script:
            continue
        for line in body.split("\n"):
            if m := _ROW.match(line):
                result.setdefault(script.group(1), []).append(
                    tuple(g.strip() for g in m.groups())
                )
    return result


def parser_for(script):
    if SD_SCRIPTS_DIR not in sys.path:
        sys.path.insert(0, SD_SCRIPTS_DIR)
    return importlib.import_module(script).setup_parser()


def parser_dests(script):
    return {a.dest for a in parser_for(script)._actions if a.dest != "help"}


def sync_section(tab, heading, body):
    """Return (new heading, new body, added (dest, disposition), stale dests)."""
    script = _SCRIPT_IN_HEADING.search(heading).group(1)
    dests = parser_dests(script)
    lines = body.split("\n")
    rows = [(i, m) for i, line in enumerate(lines) if (m := _ROW.match(line))]
    known = {m.group(1) for _, m in rows}
    stale = sorted(
        m.group(1)
        for _, m in rows
        if m.group(1) not in dests and not re.search("defect|dead", m.group(2))
    )
    gap_rows = [(i, m) for i, m in rows if "gap" in m.group(2)]
    template = next(m for _, m in gap_rows if m.group(3).startswith("expose-advanced"))
    added = []
    for dest in sorted(dests - known):
        reason = exclusion(tab, script, dest)
        disposition = "exclude" if reason else "expose-advanced"
        note = reason or template.group(4)
        new_line = f"| `{dest}` | {template.group(2)} | {disposition} | {note} |"
        # keep the gap rows alphabetical
        after = [i for i, m in gap_rows if m.group(1) < dest]
        at = (after[-1] + 1) if after else gap_rows[0][0]
        lines.insert(at, new_line)
        gap_rows = [(i + (i >= at), m) for i, m in gap_rows]
        gap_rows.append((at, _ROW.match(new_line)))
        gap_rows.sort()
        added.append((dest, disposition))
    body = "\n".join(lines)
    if added:
        n = len(added)
        # the arg count sits in the heading (lora, leco, ...) or in the body
        args = (r"(\d+)( args)", lambda m: f"{int(m.group(1)) + n}{m.group(2)}")
        new_heading = re.sub(*args, heading, count=1)
        if new_heading != heading:
            heading = new_heading
        else:
            body = re.sub(*args, body, count=1)
        body = re.sub(
            r"(Gap[- ]candidates?: )(\d+)",
            lambda m: f"{m.group(1)}{int(m.group(2)) + n}",
            body,
            count=1,
        )
    return heading, body, added, stale


def sync_tab(tab, write):
    path = gap_analysis_path(tab)
    with open(path, encoding="utf-8", newline="") as f:
        raw = f.read()
    # the reference files are CRLF; edit with \n and write the original ending back
    eol = "\r\n" if "\r\n" in raw else "\n"
    parts = _SECTION_HEADING.split(raw.replace("\r\n", "\n"))
    out = [parts[0]]
    changed = False
    has_stale = False
    for heading, body in zip(parts[1::2], parts[2::2]):
        if _SCRIPT_IN_HEADING.search(heading) and any(
            map(_ROW.match, body.split("\n"))
        ):
            heading_new, body_new, added, stale = sync_section(tab, heading, body)
            for dest, disposition in added:
                print(f"{tab}: + {dest} ({disposition})  [{heading[:60]}]")
            for dest in stale:
                print(
                    f"{tab}: ? {dest} is in the table but not in the parser  [{heading[:60]}]"
                )
            changed |= (heading_new, body_new) != (heading, body)
            has_stale |= bool(stale)
            heading, body = heading_new, body_new
        out.append(f"## {heading}")
        out.append(body)
    if changed and write:
        with open(path, "w", encoding="utf-8", newline="") as f:
            f.write("".join(out).replace("\n", eol))
    return changed, has_stale


def main():
    write = "--check" not in sys.argv
    # A table row for an argument the parser no longer has (`?` line) needs a
    # person's decision, so it fails --check like a missing row does.
    out_of_date = [t for t in TABS if any(sync_tab(t, write))]
    if out_of_date and not write:
        print("out of date:", ", ".join(out_of_date))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
