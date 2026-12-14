"""Read-only headless-browser checks of the v2 GUI, on one shared page.

They look at what a person sees and change nothing that outlives the test, so
they share a single page (a page load takes about 5 s). The ``page`` fixture
here puts that page back in its first-view state before each test: LoRA tab,
Essentials the only open section, 1400 px wide, scrolled to the top. Tests
that change values or the architecture live in ``test_v2_gui_browser.py``,
which gives each one a fresh page.
"""

import json
import re

import pytest

from kohya_gui_v2.tabs.lora_fields import ARCHITECTURE_CHOICES

from .test_v2_gui_browser import (
    MAX_DEFAULT_LORA_HEIGHT,
    TABS,
    blank_row_groups,
    box_of,
    expected_visible,
    fields_in_order,
    first_section,
    open_sections,
    page_height,
    select_tab,
    shown_section_ids,
    visible_fields,
)


@pytest.fixture
def page(first_view_page):
    return first_view_page


def test_first_page_shows_only_default_architecture_fields(page):
    """On load, per tab, nothing for another architecture is visible."""
    wrong = {}
    shown = {}
    for label, tt, registry, arch in TABS:
        select_tab(page, label, tt)
        open_sections(page, tt)
        seen = shown[tt] = visible_fields(page, tt)
        expected = expected_visible(tt, registry, arch)
        problems = {}
        if seen != expected:
            problems["shown but should not be"] = sorted(seen - expected)
            problems["missing"] = sorted(expected - seen)
        # The raw bookkeeping textbox never renders, so its section is gone.
        if f"v2_{tt}_section_architecture" in shown_section_ids(page, tt):
            problems["architecture section is shown"] = True
        gaps = blank_row_groups(page, tt)
        if gaps:
            problems["blank row groups"] = gaps
        if problems:
            wrong[tt] = problems
    assert not wrong, json.dumps(wrong, indent=1)

    # Spot checks that do not lean on the specs: names a person would look for.
    lora = shown["lora"]
    assert "v2_lora_pretrained_model_name_or_path" in lora
    assert "v2_lora_v2" in lora  # SD1/SD2 only, and sd15 is the default
    for other_arch in ("clip_l", "t5xxl", "clip_g", "ae"):
        assert f"v2_lora_{other_arch}" not in lora, other_arch
    anima = shown["anima_lllite"]
    assert not {"v2_anima_lllite_v2", "v2_anima_lllite_v_parameterization"} & anima
    assert not page.browser_errors


def test_headless_has_no_browse_buttons_and_never_opens_a_dialog(page):
    """`--headless` (as the fixture runs it) shows no Browse buttons, and Open
    or Save with no path warns instead of raising a native file dialog. A
    dialog would raise a TclError here (no display), which conftest fails on
    through the GUI log."""
    open_sections(page, "lora")
    assert visible_fields(page, "lora")
    assert page.locator(".v2-path-browse:visible").count() == 0

    page.locator(".v2-config .label-wrap").first.click()
    for name in ("Open", "Save"):
        page.locator(".v2-config button", has_text=name).first.click()
        page.locator(".toast-body", has_text="Headless").first.wait_for()
        page.locator(".toast-body .toast-close, .toast-close").first.click()
    # The page still works: the architecture dropdown still opens.
    page.locator("#v2_lora_architecture input").click()
    assert page.locator("ul[role=listbox] li").count() == len(ARCHITECTURE_CHOICES)
    assert not page.browser_errors


def test_settings_and_about_tabs_render(page):
    """v1's Settings and About tabs, reused in v2, show their content."""
    page.get_by_role("tab", name="Settings", exact=True).click()
    tooltip_box = page.get_by_label("Enable info tooltips on hover")
    tooltip_box.wait_for(state="visible")
    assert tooltip_box.is_checked()

    page.get_by_role("tab", name="About", exact=True).click()
    page.get_by_text("kohya_ss GUI release", exact=False).first.wait_for(
        state="visible"
    )
    page.get_by_role("tab", name="README", exact=True).click()
    # The README body is sanitized text, not remote images.
    page.locator(".prose h1, .prose h2").first.wait_for(state="visible")
    assert not page.browser_errors


def test_lora_opens_on_essentials_with_the_model_first_and_rank_in_view(page):
    assert first_section(page, "lora") == ["v2_lora_section_essentials", True]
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
        assert first_section(page, tt) == [f"v2_{tt}_section_essentials", True], tt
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


def test_action_bar_stays_in_view_on_a_long_page_and_start_comes_before_print(page):
    open_sections(page, "lora")  # a page thousands of pixels tall
    height = page.evaluate("document.documentElement.scrollHeight")
    assert height > 3 * 1000, height
    page.evaluate("window.scrollTo(0, document.documentElement.scrollHeight / 2)")
    page.wait_for_function("window.scrollY > 0")
    bar = page.locator(".v2-action-bar:visible").first
    for name in ("Start training", "Print training command", "Save config"):
        box = bar.get_by_role("button", name=name).bounding_box()
        assert box is not None, name
        assert 0 <= box["y"] and box["y"] + box["height"] <= 1000, (name, box)
    buttons = [t.strip() for t in bar.locator("button").all_inner_texts() if t.strip()]
    assert buttons.index("Start training") < buttons.index("Print training command")
    assert not page.browser_errors


def test_required_task_fields_show_their_help_without_a_hover(page):
    select_tab(page, "LeCo", "leco")
    help_line = page.locator("#v2_leco_prompts_file .info-text")
    help_line.wait_for(state="visible")
    assert "no image dataset is required" in help_line.inner_text()
    select_tab(page, "Anima LLLite", "anima_lllite")
    help_line = page.locator("#v2_anima_lllite_conditioning_data_dir .info-text")
    help_line.wait_for(state="visible")
    assert "same file names" in help_line.inner_text()
    assert not page.browser_errors


def test_default_lora_page_is_about_as_tall_as_v1s(page):
    """Nothing opened: Essentials packed by width, the other sections closed."""
    page.wait_for_function(
        "document.querySelectorAll('#v2_lora_section_essentials .v2-field').length > 8"
    )
    assert page_height(page) <= MAX_DEFAULT_LORA_HEIGHT, page_height(page)
    # bounded numbers are sliders with a visible range, as in v1
    assert page.locator("#v2_lora_network_dim input[type=range]").count() == 1
    assert page.locator("#v2_lora_train_batch_size input[type=range]").count() == 1
    # the filter placeholder text and the clear button do not push the toolbar
    assert box_of(page, "#v2_lora_filter")["height"] < 120
    assert not page.browser_errors


def test_essentials_is_set_apart_from_the_other_sections(page):
    def look(section):
        return page.evaluate(
            """(id) => { const s = getComputedStyle(document.getElementById(id));
                return [s.backgroundColor, s.borderLeftWidth, s.borderLeftColor].join("|"); }""",
            f"v2_lora_section_{section}",
        )

    assert look("essentials") != look("model")
    assert not page.browser_errors


def test_paths_stay_readable_at_800_px(page):
    page.set_viewport_size({"width": 800, "height": 1000})
    open_sections(page, "lora")
    widths = page.evaluate(
        """() => [...document.querySelectorAll(
                ".v2-field input[type=text], .v2-field textarea")]
            .filter((e) => e.getClientRects().length)
            .map((e) => [e.closest(".v2-field").id, Math.round(e.getBoundingClientRect().width)])"""
    )
    assert len(widths) >= 20, widths
    narrow = [w for w in widths if w[1] < 250]
    assert not narrow, narrow
    assert page.evaluate(
        "document.documentElement.scrollWidth <= document.documentElement.clientWidth + 1"
    )
    assert not page.browser_errors


def test_filter_clear_button_sits_inside_the_filter_box(page):
    box = box_of(page, "#v2_lora_filter")
    button = box_of(page, "#v2_lora_filter_clear")
    assert box and button
    assert (
        box["x"] <= button["x"]
        and button["x"] + button["width"] <= box["x"] + box["width"] + 1
    )
    assert (
        box["y"] <= button["y"]
        and button["y"] + button["height"] <= box["y"] + box["height"] + 1
    )
    assert not page.browser_errors


def test_utilities_lora_tools_and_guides_tabs_render(page):
    """v1's Utilities, LoRA tools and Guides, called as they are, show up."""
    page.get_by_role("tab", name="Utilities", exact=True).click()
    page.get_by_role("tab", name="Captioning", exact=True).wait_for(state="visible")
    page.get_by_role("tab", name="Convert model", exact=True).wait_for(state="visible")
    page.get_by_role("tab", name="LoRA tools", exact=True).click()
    page.get_by_text("This section provide various LoRA tools").wait_for(
        state="visible"
    )
    page.get_by_role("tab", name="Merge LoRA", exact=True).first.wait_for(
        state="visible"
    )
    page.get_by_role("tab", name="Guides", exact=True).click()
    page.get_by_text("Various LoRA guides and information").wait_for(state="visible")
    page.get_by_role("tab", name="Finetuning", exact=True).click()
    page.get_by_text("Various Finetuning guides and information").wait_for(
        state="visible"
    )
    assert not page.browser_errors


def test_presets_and_tensorboard_are_on_the_tabs_that_have_them_in_v1(page):
    # Tensorboard is not clicked: that would start a real process. Start shows
    # when the tensorboard binary is installed, v1's "Open" link when it is not.
    def tensorboard_buttons():
        return (
            page.locator(".v2-training-tab:visible button, .v2-training-tab:visible a")
            .filter(has_text=re.compile("tensorboard", re.IGNORECASE))
            .count()
        )

    assert page.locator("#v2_lora_presets").count() == 1
    assert page.locator("#v2_dreambooth_presets").count() == 0
    assert tensorboard_buttons() > 0
    select_tab(page, "Finetune", "finetune")
    assert page.locator("#v2_finetune_presets").count() == 1
    assert tensorboard_buttons() > 0
    select_tab(page, "LeCo", "leco")
    assert tensorboard_buttons() == 0


def test_finetune_has_a_dataset_preparation_accordion_that_builds_the_metadata(page):
    # Prepare is not clicked: that would run a script on the machine's files.
    select_tab(page, "Finetune", "finetune")
    accordion = page.locator("#v2_finetune_dataset_prep")
    accordion.wait_for(state="visible")
    label = accordion.locator(".label-wrap").first
    label.click()
    try:
        accordion.get_by_role("button", name="Prepare metadata").wait_for(
            state="visible"
        )
        accordion.get_by_role("button", name="Stop", exact=True).wait_for(
            state="visible"
        )
        accordion.get_by_label("Metadata file to write").wait_for(state="visible")
        assert accordion.get_by_role("button", name="Browse").count() == 0
    finally:
        label.click()  # the shared page goes back as it was
    assert not page.browser_errors


def test_only_the_lora_tab_has_make_sample_images(page):
    # Make is not clicked: that would start a sampling run on the machine's GPU.
    section = page.locator("#v2_lora_make_samples")
    section.wait_for(state="visible")
    label = section.locator(".label-wrap").first
    label.click()
    try:
        section.get_by_label("LoRA file").wait_for(state="visible")
        section.locator("#v2_lora_make_samples_button").wait_for(state="visible")
        section.get_by_role("button", name="Stop", exact=True).wait_for(state="visible")
        assert section.get_by_role("button", name="Browse").count() == 0  # headless
    finally:
        label.click()
    select_tab(page, "DreamBooth", "dreambooth")
    assert page.locator("[id$=_make_samples]").count() == 1  # the LoRA tab's only
    assert not page.browser_errors
