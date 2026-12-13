"""Caption the images of a folder with Florence-2 (natural-language captions).

Uses the Florence-2 code that ships with transformers, so no code is downloaded
from the Hugging Face Hub. Backs the "Florence-2 Captioning" tab.

eg: python tools/caption_florence2.py /data/10_subject --detail detailed --recursive
"""

import argparse
import os
import re
import sys
from pathlib import Path

import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from kohya_gui.custom_logging import setup_logging  # noqa: E402
from kohya_gui.image_formats import is_image_file  # noqa: E402

log = setup_logging()

DEFAULT_MODEL = "florence-community/Florence-2-large"

# The task prompts Florence-2 was trained on.
TASKS = {
    "short": "<CAPTION>",
    "detailed": "<DETAILED_CAPTION>",
    "more_detailed": "<MORE_DETAILED_CAPTION>",
}


def caption_extension(value: str) -> str:
    """argparse type: a leading dot is added, an image extension is refused."""
    value = value.strip()
    extension = value if value.startswith(".") else f".{value}"
    # Windows drops a trailing dot or space: ".png." would open the image itself.
    if not re.fullmatch(r"(\.[\w-]+)+", extension):
        raise argparse.ArgumentTypeError(f"not a file extension: {value!r}")
    if is_image_file(extension):
        raise argparse.ArgumentTypeError(
            f"{extension} is an image extension: the captions would replace the images"
        )
    return extension


def find_images(folder: Path, recursive: bool) -> list[Path]:
    files = folder.rglob("*") if recursive else folder.iterdir()
    return sorted(f for f in files if is_image_file(f.name) and f.is_file())


def one_per_caption(images: list[Path], extension: str) -> list[Path]:
    """Drop the images that share their caption file with an earlier one."""
    first = {}
    for path in images:
        key = os.path.normcase(path.with_suffix(extension))
        if first.setdefault(key, path) is not path:
            log.warning(f"Skipped {path}, it shares its caption file with {first[key]}")
    return list(first.values())


def write_caption(path: Path, text: str) -> None:
    """Write a whole caption or none: Stop can kill this process at any time.

    Replacing the file, and creating the partial one with "x", also means that a
    symlink in a downloaded dataset is never followed.
    """
    partial = path.with_name(f"{path.name}.part")
    partial.unlink(missing_ok=True)
    with open(partial, "x", encoding="utf-8") as f:
        f.write(text)
    os.replace(partial, path)


def load_model(model_id: str, device: torch.device):
    # Imported here: slow, and not needed when there is nothing to caption.
    from transformers import AutoProcessor, Florence2ForConditionalGeneration

    # Microsoft's original files (and fine-tunes of them) name their weights
    # differently: they fail with an obscure error, or load as random weights.
    wrong_format = (
        f"{model_id} is not in the transformers Florence-2 format. Use one of the "
        "florence-community models, or a model converted to that format."
    )
    dtype = torch.float32 if device.type == "cpu" else torch.float16
    try:
        model, info = Florence2ForConditionalGeneration.from_pretrained(
            model_id, dtype=dtype, output_loading_info=True
        )
    except (KeyError, RuntimeError) as e:
        raise SystemExit(f"{wrong_format} ({type(e).__name__}: {e})") from e
    if info["missing_keys"]:
        raise SystemExit(wrong_format)
    return AutoProcessor.from_pretrained(model_id), model.to(device).eval()


def generate_captions(processor, model, images: list, task: str) -> list[str]:
    inputs = processor(text=[task] * len(images), images=images, return_tensors="pt")
    with torch.inference_mode():
        ids = model.generate(
            **inputs.to(model.device, model.dtype), max_new_tokens=1024, num_beams=3
        )
    return [t.strip() for t in processor.batch_decode(ids, skip_special_tokens=True)]


def read_images(paths: list[Path]) -> tuple[list[Path], list]:
    """The readable files of `paths` and their images; the others are logged."""
    readable, images = [], []
    for path in paths:
        try:
            with Image.open(path) as image:
                images.append(image.convert("RGB"))
            readable.append(path)
        except Exception as e:  # corrupt, truncated or unsupported file
            log.warning(f"Skipped {path}, it cannot be read: {e}")
    return readable, images


def setup_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("image_folder", type=Path, help="folder with the images")
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help="Hugging Face model id or local folder, in the transformers format",
    )
    parser.add_argument("--detail", choices=TASKS, default="more_detailed")
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--caption_extension", type=caption_extension, default=".txt")
    parser.add_argument("--prefix", default="", help="text put before each caption")
    parser.add_argument("--postfix", default="", help="text put after each caption")
    parser.add_argument(
        "--recursive", action="store_true", help="also caption the subfolders"
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="replace existing caption files (default: skip their images)",
    )
    return parser


def main(argv=None) -> int:
    parser = setup_parser()
    args = parser.parse_args(argv)
    if not args.image_folder.is_dir():
        parser.error(f"not a folder: {args.image_folder}")
    if args.batch_size < 1:
        parser.error("--batch_size must be at least 1")

    images = find_images(args.image_folder, args.recursive)
    if not images:
        log.error(f"No images in {args.image_folder}")
        return 1
    images = one_per_caption(images, args.caption_extension)
    todo = images
    if not args.overwrite:
        todo = [p for p in images if not p.with_suffix(args.caption_extension).exists()]
        if len(todo) < len(images):
            log.info(
                f"Skipping {len(images) - len(todo)} images that have a caption file"
            )
        if not todo:
            return 0

    device = torch.accelerator.current_accelerator(check_available=True)
    device = device or torch.device("cpu")
    log.info(f"Loading {args.model} on {device.type}")
    processor, model = load_model(args.model, device)

    written = readable = 0
    for start in range(0, len(todo), args.batch_size):
        batch = todo[start : start + args.batch_size]
        paths, pictures = read_images(batch)
        readable += len(paths)
        if paths:
            captions = generate_captions(processor, model, pictures, TASKS[args.detail])
            for path, caption in zip(paths, captions):
                target = path.with_suffix(args.caption_extension)
                if target.exists() and not args.overwrite:
                    log.info(f"Kept {target}, written by someone else meanwhile")
                    continue
                text = " ".join(filter(None, (args.prefix, caption, args.postfix)))
                write_caption(target, text)
                written += 1
        log.info(f"{start + len(batch)}/{len(todo)} images")

    log.info(f"Wrote {written} captions for {len(todo)} images")
    return 0 if readable else 1


if __name__ == "__main__":
    sys.exit(main())
