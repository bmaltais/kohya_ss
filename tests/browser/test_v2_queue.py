"""The Queue tab, in a browser: Add to queue on a training tab puts the run in
the Queue tab, where it can be removed. No training is started.

Run: ``uv run pytest -m browser tests/browser/test_v2_queue.py``.
"""

import re

from .test_v2_e2e_train_commands import DATASET, type_into
from .test_v2_gui_browser import select_tab

RUN_NAME = "browser_queue"


def test_a_run_added_on_a_tab_shows_in_the_queue_tab_and_can_be_removed(page, tmp_path):
    select_tab(page, "LoRA", "lora")
    model = tmp_path / "model.safetensors"
    model.write_bytes(b"")
    out = tmp_path / "out"
    out.mkdir()
    for name, value in {
        "pretrained_model_name_or_path": model,
        "train_data_dir": DATASET,
        "output_dir": out,
        "output_name": RUN_NAME,
    }.items():
        type_into(page, "lora", name, str(value))
    # Gradio takes the last typed value a moment after the blur.
    page.wait_for_timeout(300)
    bar = page.locator(".v2-action-bar:visible")
    bar.get_by_role("button", name="Add to queue").click()
    toast = page.locator(".toast-body", has_text="Added")
    toast.first.wait_for(state="visible", timeout=15000)
    assert "Queue tab" in toast.first.inner_text()

    page.get_by_role("tab", name="Queue", exact=True).click()
    row = (
        page.locator("#v2_queue_table")
        .get_by_text(RUN_NAME, exact=True)
        .filter(visible=True)
    )
    row.first.wait_for(state="visible", timeout=15000)  # the page refreshes itself
    assert "The queue is off." in page.locator("#v2_queue_state").inner_text()
    assert page.locator("#v2_queue_table").get_by_text("Waiting").count() >= 1

    page.locator("#v2_queue_waiting input").click()
    page.locator("ul[role=listbox] li").filter(
        has_text=re.compile(rf"{RUN_NAME}$")
    ).first.click()
    page.get_by_role("button", name="Remove", exact=True).click()
    row.first.wait_for(state="detached", timeout=15000)
    assert not list(out.glob("*.safetensors"))  # nothing was trained
    assert not page.browser_errors
