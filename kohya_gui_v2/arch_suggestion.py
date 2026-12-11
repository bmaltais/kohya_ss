"""Suggest the architecture a pretrained model name points to.

The page never switches the Architecture dropdown by itself: a name can
mislead, and the dropdown decides which fields, script and defaults a run uses.
It shows one line, and the person decides.

`RULES` is the one table. Each pattern is matched against the last part of the
path or repo id (the file or folder name, so a parent folder called "sdxl" is no
hint). A name that matches the patterns of more than one architecture, or only
the picked one, or one the tab does not offer, gives no suggestion.
"""

import re
from typing import Optional, Sequence

# (architecture key, pattern on the lower-case name). "xl" must end a word part
# ("pixel" and "xlarge" are not SDXL); "anima" must not start "animagine".
RULES = (
    ("sd15", r"sd[-_.]?1[-_.]?5|stable[-_ ]diffusion[-_ ]v?1[-_.]5|v1-5"),
    ("sd2", r"sd[-_.]?2(?!\d)|stable[-_ ]diffusion[-_ ]2|v2-1"),
    ("sdxl", r"sd[-_ ]?xl|stable[-_ ]diffusion[-_ ]xl|xl(?![a-z])"),
    ("sd3", r"sd[-_.]?3|stable[-_ ]diffusion[-_ ]3"),
    ("flux1", r"flux"),
    ("lumina", r"lumina"),
    ("anima", r"(?<![a-z])anima(?![a-z])"),
    ("hunyuan_image", r"hunyuan"),
)


def _name(model: str) -> str:
    """The file or folder name of `model` (a path or a repo id), lower case."""
    parts = re.split(r"[\\/]+", (model or "").strip().rstrip("\\/"))
    return parts[-1].lower() if parts else ""


def suggest_architecture(
    model: str, current: str, choices: Sequence[str]
) -> Optional[str]:
    """The architecture `model` names when it is one the tab offers and not the
    one picked, else None."""
    if len(choices) < 2:
        return None
    name = _name(model)
    matched = {arch for arch, pattern in RULES if re.search(pattern, name)}
    if len(matched) != 1:
        return None
    (arch,) = matched
    return arch if arch != current and arch in choices else None


def suggestion_notice(model: str, current: str, choices: Sequence[str]) -> str:
    """The one line to show, or "" when there is nothing to suggest."""
    arch = suggest_architecture(model, current, choices)
    if arch is None:
        return ""
    return (
        f"This model's name suggests **{arch}**, but Architecture is "
        f"**{current}**. Pick **{arch}** in Architecture if that is right."
    )
