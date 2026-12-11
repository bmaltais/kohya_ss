/*
 * Live parameter filter for the kohya_gui_v2 training tabs.
 *
 * Runs in the browser only, off the DOM `input` event, so every edit is seen,
 * including select-all + delete, the clear button and Esc. Gradio's own
 * `.input` event drops events while an earlier one is pending, which left the
 * form half hidden after clearing.
 *
 * Per tab (`.v2-training-tab`):
 *   - a non-empty query hides every field that does not match, collapses the
 *     packed rows and sections left empty, and opens the sections that hold a
 *     match;
 *   - an empty query removes every hide and puts each section back to the open
 *     or closed state it had before the first keystroke.
 *
 * Gradio renders the fields of a closed section only once it is opened, so a
 * match in a closed section is found from the id maps the tab builder embeds
 * (`data-v2-filter-map`: field id -> text, `data-v2-section-map`: field id ->
 * section id). Opening the section renders its fields; a MutationObserver then
 * re-applies the query to them. Only the `v2-filter-hidden` class is toggled, so
 * Gradio's own `visible` handling (architecture) is never overwritten.
 */
(function () {
    "use strict";

    const HIDDEN = "v2-filter-hidden";
    const PREV_OPEN = "data-v2-filter-prev-open";
    const OPENED = "data-v2-filter-opened";
    const BOX = ".v2-filter textarea, .v2-filter input";

    const mapCache = new WeakMap();

    function maps(root) {
        const host = root.querySelector("[data-v2-filter-map]");
        if (!host) return null;
        let entry = mapCache.get(host);
        if (!entry) {
            try {
                entry = {
                    text: JSON.parse(host.getAttribute("data-v2-filter-map") || "{}"),
                    section: JSON.parse(host.getAttribute("data-v2-section-map") || "{}"),
                };
            } catch (e) {
                entry = { text: {}, section: {} };
            }
            mapCache.set(host, entry);
        }
        return entry;
    }

    const labelOf = (acc) => acc.querySelector(".label-wrap");
    const isOpen = (acc) => {
        const lw = labelOf(acc);
        return !!lw && lw.classList.contains("open");
    };

    function setOpen(acc, wanted) {
        const lw = labelOf(acc);
        if (lw && isOpen(acc) !== wanted) lw.click();
    }

    function clearFilter(root) {
        root.querySelectorAll("." + HIDDEN).forEach((el) => el.classList.remove(HIDDEN));
        root.querySelectorAll(".v2-section").forEach((acc) => {
            const prev = acc.getAttribute(PREV_OPEN);
            if (prev !== null) setOpen(acc, prev === "1");
            acc.removeAttribute(PREV_OPEN);
            acc.removeAttribute(OPENED);
        });
    }

    function applyFilter(root, query) {
        const q = (query || "").toLowerCase().trim();
        if (!q) {
            clearFilter(root);
            return;
        }
        const data = maps(root);
        if (!data) return;
        const sections = Array.from(root.querySelectorAll(".v2-section"));

        // Remember each section's state once, before the filter first moves it.
        sections.forEach((acc) => {
            if (!acc.hasAttribute(PREV_OPEN)) {
                acc.setAttribute(PREV_OPEN, isOpen(acc) ? "1" : "0");
            }
        });

        // Static matches per section, rendered or not.
        const matchedInSection = new Map();
        Object.keys(data.text).forEach((id) => {
            if (!data.text[id].toLowerCase().includes(q)) return;
            const sec = data.section[id];
            matchedInSection.set(sec, (matchedInSection.get(sec) || 0) + 1);
        });

        // Fields that are rendered: hide the ones that do not match.
        root.querySelectorAll(".v2-field").forEach((el) => {
            const hay = (data.text[el.id] || el.id || "").toLowerCase();
            const target = el.closest(".v2-path-row") || el;
            target.classList.toggle(HIDDEN, !hay.includes(q));
        });

        // Packed rows with no visible field left collapse.
        root.querySelectorAll(".v2-row-group").forEach((group) => {
            // A path field hides through its Browse row, not through itself.
            const units = group.querySelectorAll(".v2-field");
            const any = Array.from(units).some(
                (u) => !(u.closest(".v2-path-row") || u).classList.contains(HIDDEN)
            );
            group.classList.toggle(HIDDEN, !any);
        });

        sections.forEach((acc) => {
            const rendered = acc.querySelectorAll(".v2-field").length > 0;
            const shown = rendered
                ? Array.from(acc.querySelectorAll(".v2-field")).some(
                      (el) => !(el.closest(".v2-path-row") || el).classList.contains(HIDDEN)
                  )
                : (matchedInSection.get(acc.id) || 0) > 0;
            acc.classList.toggle(HIDDEN, !shown);
            // Open a section with a match once; a later manual toggle is respected.
            if (shown && !acc.hasAttribute(OPENED)) {
                acc.setAttribute(OPENED, "1");
                setOpen(acc, true);
            }
        });
    }

    const rootOf = (el) => el.closest(".v2-training-tab");
    const boxOf = (root) => root.querySelector(BOX);

    function reapply(root) {
        const box = boxOf(root);
        if (box && box.value.trim()) applyFilter(root, box.value);
    }

    function clearBox(root) {
        const box = boxOf(root);
        if (!box) return;
        box.value = "";
        // Lets Gradio's own binding see the empty value too.
        box.dispatchEvent(new Event("input", { bubbles: true }));
        box.focus();
    }

    document.addEventListener(
        "input",
        (e) => {
            if (!e.target.closest || !e.target.closest(".v2-filter")) return;
            const root = rootOf(e.target);
            if (root) applyFilter(root, e.target.value);
        },
        true
    );

    document.addEventListener(
        "keydown",
        (e) => {
            if (e.key !== "Escape" || !e.target.closest || !e.target.closest(".v2-filter")) {
                return;
            }
            const root = rootOf(e.target);
            if (root && e.target.value) clearBox(root);
        },
        true
    );

    document.addEventListener(
        "click",
        (e) => {
            const btn = e.target.closest && e.target.closest(".v2-filter-clear");
            if (!btn) return;
            const root = rootOf(btn);
            if (root) clearBox(root);
        },
        true
    );

    // Fields appear when a section is opened or a tab is first shown, and
    // change when the architecture does: keep an active query applied.
    let pending = false;
    new MutationObserver(() => {
        if (pending) return;
        pending = true;
        requestAnimationFrame(() => {
            pending = false;
            document.querySelectorAll(".v2-training-tab").forEach(reapply);
        });
    }).observe(document.documentElement, { childList: true, subtree: true });
})();
