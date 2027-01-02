"""The image files the trainer reads, in one place.

sd-scripts' `library/dataset.py` reads these extensions (and AVIF when its
plugin is there; the GUI leaves AVIF aside). Every GUI picker, counter and
captioning helper takes its list from here, so a format the trainer accepts is
never filtered out by the GUI.

Importing `pillow_jxl` is what registers JPEG XL with Pillow. Its DLLs can be
blocked (Windows Smart App Control, #3723), and then only `.jxl` is dropped, as
sd-scripts does: the GUI must still start.
"""

import os

from gradio import processing_utils
from PIL import Image

from .custom_logging import setup_logging

log = setup_logging()

IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".webp", ".bmp")

try:
    import pillow_jxl  # noqa: F401
except ImportError as e:
    log.warning(f"JPEG XL is off, .jxl images are ignored: {e}")
else:
    IMAGE_EXTENSIONS += (".jxl",)

# Browsers cannot be relied on to draw these, so `browser_preview` converts them.
_NOT_BROWSER_SAFE = (".jxl",)


def is_image_file(name: str) -> bool:
    """True when `name` ends in an image extension the trainer reads, any case."""
    return name.lower().endswith(IMAGE_EXTENSIONS)


def browser_preview(path: str):
    """What to hand to `gr.Image` for the image at `path`.

    A `.jxl` comes back as a loaded PIL image, which Gradio caches as webp. Any
    other format is returned as the path, unchanged. An unreadable file gives
    None, so one bad file does not break a page of previews.
    """
    if not path or not path.lower().endswith(_NOT_BROWSER_SAFE):
        return path
    # Gradio applies its allowed_paths rule only to paths, and a PIL image
    # skips it. Apply the same rule here. gradio is pinned exactly, so the
    # private helper is stable; False means "not an upload", the rule for a
    # path the app serves.
    processing_utils._check_allowed(path, False)
    try:
        with Image.open(path) as image:
            image.load()
            return image
    except Exception as e:  # corrupt, truncated or unsupported file
        log.warning(f"Could not preview {os.path.basename(path)}: {e}")
        return None
