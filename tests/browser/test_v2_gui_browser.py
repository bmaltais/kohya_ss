"""Headless-browser checks of the v2 GUI: what a person actually sees.

These assert real DOM visibility (an element has a layout box), not Gradio's
config, because the defects they guard only show in a browser: architecture
fields shown before any dropdown was touched, a filter that stays stuck after
it is cleared, blank gaps where fields were hidden.

Run: ``uv run pytest -m browser tests/browser`` (about 20 s). One GUI process
serves the module (see conftest.py). Gradio renders a closed accordion's fields
only once it is opened, and a hidden component not at all, so ``open_sections``
opens every visible section before a test lists what is visible.
"""

import json
import re
import time

from kohya_gui_v2.tabs.anima_lllite_fields import ANIMA_LLLITE_REGISTRY
from kohya_gui_v2.tabs.dreambooth_fields import DREAMBOOTH_REGISTRY
from kohya_gui_v2.tabs.finetune_fields import FINETUNE_REGISTRY
from kohya_gui_v2.tabs.leco_fields import LECO_REGISTRY
from kohya_gui_v2.tabs.lora_fields import LORA_REGISTRY
from kohya_gui_v2.tabs.textual_inversion_fields import TEXTUAL_INVERSION_REGISTRY

# (tab label, training type, registry, default architecture)


TABS = [
    ("LoRA", "lora", LORA_REGISTRY, "sd15"),
    ("DreamBooth", "dreambooth", DREAMBOOTH_REGISTRY, "sd15"),
    ("Finetune", "finetune", FINETUNE_REGISTRY, "base"),
    ("Textual Inversion", "textual_inversion", TEXTUAL_INVERSION_REGISTRY, "sd_v1v2"),
    ("LeCo", "leco", LECO_REGISTRY, "sd15"),
    ("Anima LLLite", "anima_lllite", ANIMA_LLLITE_REGISTRY, "anima_lllite"),
]

# The LoRA type an architecture falls back to when the default is not offered.


LORA_TYPE_FOR_ARCH = {"flux1": "Flux1"}


def expected_visible(training_type, registry, arch, lora_type=None):
    """Field ids that must be visible for `arch` with every field at default.

    Written out here, from the specs' own `archs` and `visible_when`, rather
    than by the code under test: the test is an independent oracle. The
    architecture dropdown and the raw `training_type` box never count.
    """
    specs = [s for s in registry if s.name not in ("architecture", "training_type")]
    raw = {s.name: s.default for s in specs}
    if training_type == "lora":
        raw["LoRA_type"] = lora_type or LORA_TYPE_FOR_ARCH.get(arch, "Standard")
    return {
        f"v2_{training_type}_{s.name}"
        for s in specs
        if not s.hidden and s.supports_arch(arch) and s.supports_visibility(raw)
    }


def visible_fields(page, training_type):
    return set(
        page.evaluate(
            """(tt) => [...document.querySelectorAll(`[id^="v2_${tt}_"].v2-field`)]
                .filter((e) => e.getClientRects().length > 0).map((e) => e.id)""",
            training_type,
        )
    )


def open_section_ids(page, training_type):
    return set(
        page.evaluate(
            """(tt) => [...document.querySelectorAll(`[id^="v2_${tt}_section_"]`)]
                .filter((a) => a.getClientRects().length > 0
                    && a.querySelector(".label-wrap.open")).map((a) => a.id)""",
            training_type,
        )
    )


def shown_section_ids(page, training_type):
    return set(
        page.evaluate(
            """(tt) => [...document.querySelectorAll(`[id^="v2_${tt}_section_"]`)]
                .filter((a) => a.getClientRects().length > 0).map((a) => a.id)""",
            training_type,
        )
    )


def open_sections(page, training_type):
    """Open every visible section and wait until its fields are rendered."""
    page.evaluate(
        """(tt) => document.querySelectorAll(`[id^="v2_${tt}_section_"]`).forEach((a) => {
            const lw = a.querySelector(".label-wrap");
            if (lw && a.getClientRects().length && !lw.classList.contains("open")) lw.click();
        })""",
        training_type,
    )
    page.wait_for_function(
        """(tt) => [...document.querySelectorAll(`[id^="v2_${tt}_section_"]`)]
            .filter((a) => a.getClientRects().length > 0)
            .every((a) => a.querySelectorAll(".v2-field").length > 0)""",
        arg=training_type,
    )


def blank_row_groups(page, training_type):
    """Visible packed rows that hold no visible field: blank gaps."""
    return page.evaluate(
        """(tt) => [...document.querySelectorAll(`.v2-training-tab .v2-row-group`)]
            .filter((g) => g.closest(`[id^="v2_${tt}_section_"]`))
            .filter((g) => g.getClientRects().length > 0)
            .filter((g) => ![...g.querySelectorAll(".v2-field")]
                .some((f) => f.getClientRects().length > 0)).length""",
        training_type,
    )


def eventually(read, expected, timeout=6.0):
    """Poll `read()` until it equals `expected`; return the last value read."""
    deadline = time.monotonic() + timeout
    value = read()
    while value != expected and time.monotonic() < deadline:
        time.sleep(0.05)
        value = read()
    return value


def select_tab(page, label, training_type):
    page.get_by_role("tab", name=label, exact=True).click()
    page.locator(f"#v2_{training_type}_filter").wait_for(state="visible")


def choose_architecture(page, training_type, arch):
    page.locator(f"#v2_{training_type}_architecture input").click()
    page.locator("ul[role=listbox] li").filter(
        has_text=re.compile(rf"^\W*{re.escape(arch)}$")
    ).click()


def lora_type_options(page):
    page.locator("#v2_lora_LoRA_type input").click()
    options = [
        t.strip().lstrip("✓").strip()
        for t in page.locator("ul[role=listbox] li").all_inner_texts()
    ]
    page.keyboard.press("Escape")
    return options


def _check_architecture(page, arch):
    choose_architecture(page, "lora", arch)
    expected = expected_visible("lora", LORA_REGISTRY, arch)
    open_sections(page, "lora")
    seen = eventually(lambda: visible_fields(page, "lora"), expected)
    assert seen == expected, (arch, sorted(seen ^ expected))
    assert blank_row_groups(page, "lora") == 0, arch

    for name in ("clip_l", "t5xxl", "clip_g", "ae", "v2"):
        should_show = (name in {"clip_l", "t5xxl", "ae"} and arch == "flux1") or (
            name == "v2" and arch == "sd15"
        )
        assert (f"v2_lora_{name}" in seen) == should_show, (arch, name)

    if arch == "sdxl":
        return  # its LoRA types are covered in test_v2_visibility.py
    types = lora_type_options(page)
    if arch == "flux1":
        assert types[:2] == ["Flux1", "Flux1 OFT"], types
        assert "Standard" not in types
        assert page.locator("#v2_lora_LoRA_type input").input_value() == "Flux1"
    else:
        assert "Standard" in types
        assert not {"Flux1", "Flux1 OFT", "Lumina", "Anima"} & set(types), types


def open_config(page, path):
    """Type `path` in the tab's Configuration File box and press Open."""
    page.locator(".v2-config .label-wrap").first.click()
    box = page.locator(".v2-config input, .v2-config textarea").first
    box.wait_for(state="visible")
    # Gradio takes the typed value a moment after the input event (and after
    # the accordion has rendered); a click straight away runs Open on "".
    page.wait_for_timeout(300)
    box.fill(str(path))
    page.wait_for_timeout(300)
    page.locator(".v2-config button", has_text="Open").first.click()


def test_switching_lora_architecture(page, tmp_path):
    """The dropdown, and Open, show and hide the right fields, rows and types."""
    open_sections(page, "lora")
    for arch in ("sdxl", "flux1", "sd15"):
        _check_architecture(page, arch)

    # A config for another architecture lands on its fields and a LoRA type
    # that architecture offers (the server never rejects the type in flight).
    config = tmp_path / "flux.toml"
    config.write_text('architecture = "flux1"\nLoRA_type = "Flux1 OFT"\n')
    open_config(page, config)
    expected = expected_visible("lora", LORA_REGISTRY, "flux1", "Flux1 OFT")
    arch_box = page.locator("#v2_lora_architecture input")
    assert eventually(arch_box.input_value, "flux1") == "flux1"
    open_sections(page, "lora")
    seen = eventually(lambda: visible_fields(page, "lora"), expected)
    assert seen == expected, sorted(seen ^ expected)
    assert page.locator("#v2_lora_LoRA_type input").input_value() == "Flux1 OFT"
    assert {"v2_lora_clip_l", "v2_lora_t5xxl", "v2_lora_ae"} <= seen
    assert "v2_lora_v2" not in seen
    assert not page.browser_errors


def _filter_box(page):
    return page.locator("#v2_lora_filter input, #v2_lora_filter textarea").first


def _clear_by_button(page):
    page.locator("#v2_lora_filter_clear").click()


def _clear_by_escape(page):
    _filter_box(page).press("Escape")


def _clear_by_select_all_delete(page):
    box = _filter_box(page)
    box.press("Control+a")
    box.press("Backspace")


def _typed_filter_matches(page):
    haystack = json.loads(
        page.locator("[data-v2-filter-map]").first.get_attribute("data-v2-filter-map")
    )
    return {
        i
        for i in expected_visible("lora", LORA_REGISTRY, "sd15")
        if "learning" in haystack[i].lower()
    }


def test_filter_shows_matches_and_every_way_of_clearing_restores_the_page(page):
    """Typing "learning" shows its matches (and opens their sections); then
    the clear button, Esc and select-all + delete each put back exactly the
    fields and open sections the page had before the first keystroke."""
    before_fields = visible_fields(page, "lora")
    before_open = open_section_ids(page, "lora")
    assert before_fields and before_open
    box = _filter_box(page)
    expected = _typed_filter_matches(page)
    assert len(expected) >= 3

    for clear in (_clear_by_button, _clear_by_escape, _clear_by_select_all_delete):
        name = clear.__name__
        box.click()
        page.keyboard.type("learning")
        shown = eventually(lambda: visible_fields(page, "lora"), expected)
        assert shown == expected, (name, sorted(shown ^ expected))
        # A section that was closed holds a match, so the filter opened it.
        assert "v2_lora_loraplus_lr_ratio" in shown, name
        assert {"v2_lora_section_network", "v2_lora_section_basic"} <= open_section_ids(
            page, "lora"
        ), name
        assert blank_row_groups(page, "lora") == 0, name

        clear(page)
        assert box.input_value() == "", name
        fields = eventually(lambda: visible_fields(page, "lora"), before_fields)
        assert fields == before_fields, (name, sorted(fields ^ before_fields))
        open_now = eventually(lambda: open_section_ids(page, "lora"), before_open)
        assert open_now == before_open, (name, sorted(open_now ^ before_open))
        assert page.locator(".v2-filter-hidden").count() == 0, name
    assert not page.browser_errors


def field_value(page, training_type, name):
    checked = page.locator(f"#v2_{training_type}_{name} input[type=radio]:checked")
    if checked.count():
        return checked.evaluate("e => e.value")
    box = page.locator(
        f"#v2_{training_type}_{name} input, #v2_{training_type}_{name} textarea"
    ).first
    return box.input_value()


def test_fresh_lora_form_is_ready_to_train_and_architecture_sets_resolution(
    page, tmp_path
):
    """A fresh LoRA form shows v1's ready-to-train values; picking SDXL sets
    its resolution; an edited resolution survives the next pick; opening a
    config never applies an architecture's defaults."""
    open_sections(page, "lora")
    assert float(field_value(page, "lora", "learning_rate")) == 1e-4
    assert field_value(page, "lora", "optimizer_type") == "AdamW8bit"
    assert field_value(page, "lora", "lr_scheduler") == "cosine"
    assert field_value(page, "lora", "resolution") == "512,512"
    assert field_value(page, "lora", "network_dim") == "8"
    assert field_value(page, "lora", "save_precision") == "fp16"

    choose_architecture(page, "lora", "sdxl")
    resolution = lambda: field_value(page, "lora", "resolution")
    assert eventually(resolution, "1024,1024") == "1024,1024"

    edited = page.locator("#v2_lora_resolution input, #v2_lora_resolution textarea")
    edited.first.fill("768,768")
    edited.first.blur()
    assert eventually(resolution, "768,768") == "768,768"
    choose_architecture(page, "lora", "flux1")
    # The switch has run when Flux's own default (weighting scheme "uniform",
    # set in the same event as the resolution default) is on the page; the
    # edited resolution is still there.
    assert eventually(lambda: field_value(page, "lora", "weighting_scheme"), "uniform")
    assert resolution() == "768,768"

    # Open takes every value from the file, the architecture's defaults included.
    config = tmp_path / "sdxl.toml"
    config.write_text('architecture = "sdxl"\n')
    open_config(page, config)
    arch_box = page.locator("#v2_lora_architecture input")
    assert eventually(arch_box.input_value, "sdxl") == "sdxl"
    assert eventually(resolution, "512,512") == "512,512"
    assert not page.browser_errors


# ── W7a: what a person sees first on a tab, before opening anything ───────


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
    assert page.evaluate("""() => !!document.querySelector(
            '#v2_lora_section_essentials #v2_lora_lr_scheduler_num_cycles')""")
    assert not page.browser_errors


# ── W7b: density, narrow viewport, radios, aligned buttons ─────────────────

# v1's default LoRA page is 1,370 px tall in the same harness (measured at
# 1400 px wide, classic GUI, LoRA tab); v2 may be 1.3 times that.
V1_DEFAULT_LORA_HEIGHT = 1370


# v1 has no Make sample images section: its closed accordion is one more row (50 px).
MAKE_SAMPLES_HEIGHT = 50
MAX_DEFAULT_LORA_HEIGHT = int(V1_DEFAULT_LORA_HEIGHT * 1.3) + MAKE_SAMPLES_HEIGHT


def page_height(page):
    return page.evaluate("document.documentElement.scrollHeight")


def box_of(page, selector):
    return page.locator(selector).first.bounding_box()


def max_gap_between_rows(page, training_type):
    """Largest vertical gap (px) between consecutive visible rows of fields
    within a section: a hidden field's leftover band shows up here."""
    return page.evaluate(
        """(tt) => {
            let gap = 0;
            document.querySelectorAll(`[id^="v2_${tt}_section_"]`).forEach((section) => {
                const rows = [...section.querySelectorAll(".v2-row-group")]
                    .filter((g) => g.getClientRects().length)
                    .map((g) => g.getBoundingClientRect())
                    .sort((a, b) => a.top - b.top);
                for (let i = 1; i < rows.length; i++)
                    gap = Math.max(gap, rows[i].top - rows[i - 1].bottom);
            });
            return gap;
        }""",
        training_type,
    )


def test_sdxl_has_no_empty_bands(page):
    choose_architecture(page, "lora", "sdxl")
    expected = expected_visible("lora", LORA_REGISTRY, "sdxl")
    open_sections(page, "lora")
    seen = eventually(lambda: visible_fields(page, "lora"), expected)
    assert seen == expected, sorted(seen ^ expected)
    assert blank_row_groups(page, "lora") == 0
    assert max_gap_between_rows(page, "lora") <= 40
    assert not page.browser_errors


def test_short_choices_are_radios(page):
    open_sections(page, "lora")
    radios = page.locator("#v2_lora_save_precision input[type=radio]")
    assert radios.count() == 4
    assert (
        page.locator("#v2_lora_save_precision input[type=radio]:checked").evaluate(
            "e => e.value"
        )
        == "fp16"
    )
    assert (
        page.locator(
            "#v2_lora_save_precision select, #v2_lora_save_precision input[role=listbox]"
        ).count()
        == 0
    )
    # picking another one is a real change of value
    page.locator("#v2_lora_save_precision label", has_text="bf16").click()
    assert (
        eventually(
            lambda: page.locator(
                "#v2_lora_save_precision input[type=radio]:checked"
            ).evaluate("e => e.value"),
            "bf16",
        )
        == "bf16"
    )
    assert not page.browser_errors


def test_browse_buttons_are_input_height_icon_buttons_with_a_label(desktop_page):
    page = desktop_page
    page.wait_for_function("document.querySelectorAll('.v2-path-browse').length > 2")
    rows = page.evaluate("""() => [...document.querySelectorAll(".v2-path-row")]
            .filter((r) => r.getClientRects().length)
            .map((r) => {
                const input = r.querySelector("input, textarea").getBoundingClientRect();
                const btn = r.querySelector(".v2-path-browse");
                const b = btn.getBoundingClientRect();
                return { id: r.querySelector(".v2-field").id, dh: Math.abs(b.height - input.height),
                    dbottom: Math.abs(b.bottom - input.bottom), width: b.width,
                    label: btn.getAttribute("aria-label") || btn.textContent.trim() };
            })""")
    assert rows
    for row in rows:
        assert row["dh"] <= 2 and row["dbottom"] <= 2, row
        assert 24 <= row["width"] <= 60, row
        assert row["label"].lower().startswith("browse"), row
    page.locator(".v2-path-browse").first.hover()
    assert page.locator(".v2-path-browse").first.get_attribute("title")
    assert page.locator(".v2-path-browse").first.get_attribute("aria-label")
    assert not page.browser_errors


# ── W7c: v1's newcomer aids ────────────────────────────────────────────────


def test_picking_a_lora_preset_changes_visible_fields_and_the_architecture(page):
    rank = page.locator("#v2_lora_network_dim input[type=number]")
    resolution = page.locator("#v2_lora_resolution input, #v2_lora_resolution textarea")
    assert rank.input_value() == "8"
    page.locator("#v2_lora_presets input").click()
    page.locator("ul[role=listbox] li").filter(
        has_text="SDXL - LoRA AI_Now ADamW v1.0"
    ).click()
    assert eventually(lambda: rank.input_value(), "32") == "32"
    assert eventually(lambda: resolution.first.input_value(), "1024,1024") == (
        "1024,1024"
    )
    # the preset is an SDXL one: the architecture follows, as it does for Open
    assert (
        eventually(
            lambda: page.locator("#v2_lora_architecture input").input_value(), "sdxl"
        )
        == "sdxl"
    )
    assert not page.browser_errors


def test_an_sdxl_model_name_suggests_sdxl_and_leaves_the_architecture_alone(page):
    notice = page.locator("#v2_lora_arch_suggestion")
    architecture = page.locator("#v2_lora_architecture input")
    model = page.locator(
        "#v2_lora_pretrained_model_name_or_path textarea, "
        "#v2_lora_pretrained_model_name_or_path input"
    ).first
    assert architecture.input_value() == "sd15"
    assert notice.count() == 0 or not notice.is_visible()

    model.fill("/models/juggernautXL_v9.safetensors")
    notice.wait_for(state="visible")
    assert "sdxl" in notice.inner_text()
    assert architecture.input_value() == "sd15"  # never switched by itself

    model.fill("/models/dreamshaper_8.safetensors")  # no hint: the line goes away
    notice.wait_for(state="hidden")
    assert architecture.input_value() == "sd15"
    assert not page.browser_errors
