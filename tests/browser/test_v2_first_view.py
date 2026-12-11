"""W7a in a browser: what a person sees first on a tab, before opening anything.

Run: ``env -u DISPLAY -u WAYLAND_DISPLAY -u XAUTHORITY uv run pytest -m browser
tests/browser``. Helpers come from test_v2_gui_browser.py.
"""

from .test_v2_gui_browser import (
    eventually,
    open_sections,
    select_tab,
    visible_fields,
)


def first_section(page, training_type):
    """(id, is open) of the first visible section of the tab, top to bottom."""
    return page.evaluate(
        """(tt) => {
            const s = [...document.querySelectorAll(`[id^="v2_${tt}_section_"]`)]
                .filter((a) => a.getClientRects().length > 0)
                .sort((a, b) => a.getBoundingClientRect().top - b.getBoundingClientRect().top)[0];
            return [s.id, !!s.querySelector(".label-wrap.open")];
        }""",
        training_type,
    )


def fields_in_order(page, training_type):
    """Visible field ids of the tab in page order (top to bottom)."""
    return page.evaluate(
        """(tt) => [...document.querySelectorAll(`[id^="v2_${tt}_"].v2-field`)]
            .filter((e) => e.getClientRects().length > 0)
            .sort((a, b) => a.getBoundingClientRect().top - b.getBoundingClientRect().top
                || a.getBoundingClientRect().left - b.getBoundingClientRect().left)
            .map((e) => e.id)""",
        training_type,
    )


def test_lora_opens_on_essentials_with_the_model_first_and_rank_in_view(page):
    assert first_section(page, "lora") == ("v2_lora_section_essentials", True)
    # nothing was opened: the fields a person sets are already on the page
    seen = visible_fields(page, "lora")
    for name in (
        "pretrained_model_name_or_path",
        "train_data_dir",
        "output_dir",
        "resolution",
        "LoRA_type",
        "network_dim",
        "network_alpha",
        "learning_rate",
        "optimizer_type",
        "lr_scheduler",
        "max_train_epochs",
        "train_batch_size",
    ):
        assert f"v2_lora_{name}" in seen, name
    assert fields_in_order(page, "lora")[0] == "v2_lora_pretrained_model_name_or_path"
    # the scheduler minutiae are not on the default page
    assert "v2_lora_lr_scheduler_num_cycles" not in seen
    assert "v2_lora_lr_decay_steps" not in seen
    assert not page.browser_errors


def test_each_tab_opens_on_essentials_with_the_model_first(page):
    for label, tt in (
        ("DreamBooth", "dreambooth"),
        ("Finetune", "finetune"),
        ("Textual Inversion", "textual_inversion"),
        ("LeCo", "leco"),
        ("Anima LLLite", "anima_lllite"),
    ):
        select_tab(page, label, tt)
        assert first_section(page, tt) == (f"v2_{tt}_section_essentials", True), tt
        order = fields_in_order(page, tt)
        assert order[0] == f"v2_{tt}_pretrained_model_name_or_path", (tt, order[:3])
    assert not page.browser_errors


def test_leco_prompts_file_and_lllite_conditioning_dir_are_visible_on_load(page):
    select_tab(page, "LeCo", "leco")
    assert "v2_leco_prompts_file" in visible_fields(page, "leco")
    assert "v2_leco_cache_latents" not in visible_fields(page, "leco")
    select_tab(page, "Anima LLLite", "anima_lllite")
    assert "v2_anima_lllite_conditioning_data_dir" in visible_fields(
        page, "anima_lllite"
    )
    # one architecture only: no dropdown to pick from
    assert not page.locator("#v2_anima_lllite_architecture").is_visible()
    assert page.locator("#v2_lora_architecture").count() == 1
    assert not page.browser_errors


def test_tabs_have_a_description_and_there_is_no_preview_tab(page):
    assert page.get_by_role("tab", name="Preview", exact=True).count() == 0
    select_tab(page, "LeCo", "leco")
    text = page.locator(".v2-tab-description:visible").first.inner_text()
    assert "no image dataset is required" in text
    assert not page.browser_errors


def test_cosine_with_restarts_shows_num_cycles_in_essentials(page):
    assert "v2_lora_lr_scheduler_num_cycles" not in visible_fields(page, "lora")
    field = page.locator("#v2_lora_lr_scheduler input")
    field.click()
    page.locator("ul[role=listbox] li").filter(has_text="cosine_with_restarts").click()
    seen = eventually(
        lambda: "v2_lora_lr_scheduler_num_cycles" in visible_fields(page, "lora"), True
    )
    assert seen is True
    assert "v2_lora_lr_scheduler_power" not in visible_fields(page, "lora")
    # the knob sits in Essentials, so no section had to be opened
    assert page.evaluate(
        """() => !!document.querySelector(
            '#v2_lora_section_essentials #v2_lora_lr_scheduler_num_cycles')"""
    )
    assert not page.browser_errors


def test_action_bar_stays_in_view_on_a_long_page_and_start_comes_before_print(page):
    open_sections(page, "lora")  # a page thousands of pixels tall
    height = page.evaluate("document.documentElement.scrollHeight")
    assert height > 3 * 1000, height
    page.evaluate("window.scrollTo(0, document.documentElement.scrollHeight / 2)")
    page.wait_for_timeout(300)
    bar = page.locator(".v2-action-bar:visible").first
    for name in ("Start training", "Print training command", "Save config"):
        box = bar.get_by_role("button", name=name).bounding_box()
        assert box is not None, name
        assert 0 <= box["y"] and box["y"] + box["height"] <= 1000, (name, box)
    buttons = [t.strip() for t in bar.locator("button").all_inner_texts() if t.strip()]
    assert buttons.index("Start training") < buttons.index("Print training command")
    assert not page.browser_errors
