"""Offline-safe Gradio GUI shell (issue #3508).

Covers theme fonts, About README sanitization, analytics default, and
CDN HTML rewriting for iframe-resizer / Google Fonts preconnects.
"""

import os
import sys
from pathlib import Path
from urllib.parse import urlparse

import pytest
from conftest import load_launcher

_repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _repo_root not in sys.path:
    sys.path.insert(0, _repo_root)

from kohya_gui import classic_ui  # noqa: E402
from kohya_gui.class_gui_config import KohyaSSGUIConfig  # noqa: E402
from kohya_gui.offline_assets import (  # noqa: E402
    build_offline_theme,
    load_iframe_resizer_js,
    rewrite_html_for_offline,
    sanitize_readme_for_about,
    theme_stylesheet_urls,
)

_GOOGLE_FONTS_HOSTS = frozenset({"fonts.googleapis.com", "fonts.gstatic.com"})


def _url_hostname(url: str) -> str:
    """Return the URL hostname (CodeQL-safe host check, not a substring)."""
    return (urlparse(url).hostname or "").lower()


def _is_google_fonts_url(url: str) -> bool:
    return _url_hostname(url) in _GOOGLE_FONTS_HOSTS


# --- Cycle 1: system / local fonts (no Google Fonts) ---


def test_ui_theme_does_not_emit_google_fonts_stylesheet():
    theme = build_offline_theme()
    urls = theme_stylesheet_urls(theme)
    for url in urls:
        assert not _is_google_fonts_url(url)
    assert urls == []


def test_google_font_remote_fallback_is_detected_for_contrast():
    """Guard: GoogleFont still emits a fonts.googleapis URL when not bundled.

    Gradio 6's stock Default() uses local Source Sans Pro (no CDN). A
    deliberately unknown GoogleFont name still falls back to the CDN, so
    theme_stylesheet_urls must keep detecting that URL — and our offline
    helper must not produce one.
    """
    from gradio.themes.utils.fonts import GoogleFont

    remote = GoogleFont("Definitely Not A Bundled Gradio Font XYZ")
    sheet = remote.stylesheet()
    assert sheet.get("url")
    assert _is_google_fonts_url(sheet["url"])

    # Offline theme must still emit zero external stylesheet URLs.
    assert theme_stylesheet_urls(build_offline_theme()) == []


# --- Cycle 2: About / README offline-safe content ---


def test_about_readme_content_has_no_remote_image_hosts():
    sample = "\n".join(
        [
            "# Kohya's GUI",
            "[![GitHub stars](https://img.shields.io/github/stars/bmaltais/kohya_ss?style=social)](https://github.com/bmaltais/kohya_ss/stargazers)",
            "[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/camenduru/kohya_ss-colab)",
            "![local](./assets/style.css)",
            '<img src="https://img.shields.io/github/license/bmaltais/kohya_ss" />',
            "Body text stays.",
        ]
    )
    cleaned = sanitize_readme_for_about(sample)
    assert "img.shields.io" not in cleaned
    assert "colab.research.google.com/assets/colab-badge.svg" not in cleaned
    assert "colab-badge.svg" not in cleaned
    assert "![local](./assets/style.css)" in cleaned
    assert "Body text stays." in cleaned


def test_sanitize_readme_for_about_on_real_readme():
    readme_path = Path(_repo_root) / "README.md"
    if not readme_path.is_file():
        pytest.skip("README.md missing")
    cleaned = sanitize_readme_for_about(readme_path.read_text(encoding="utf-8"))
    assert "img.shields.io" not in cleaned
    assert "colab-badge.svg" not in cleaned
    assert "colab.research.google.com/assets/" not in cleaned


# --- Cycle 3: Gradio analytics disabled ---


@pytest.mark.parametrize("gui", [load_launcher(), classic_ui], ids=["new", "classic"])
def test_blocks_created_with_analytics_disabled(gui, monkeypatch):
    monkeypatch.chdir(_repo_root)
    ui, shell_params = gui.initialize_ui_interface(
        config=KohyaSSGUIConfig(config_file_path="./no-config.toml"),
        config_file_path="./no-config.toml",
        headless=True,
        release_info="test-release",
        readme_content="# readme",
    )
    assert ui.analytics_enabled is False
    # Gradio 6: css/head/theme go to launch(), not Blocks().
    assert shell_params["css"] and shell_params["head"]
    for url in theme_stylesheet_urls(shell_params["theme"]):
        assert not _is_google_fonts_url(url)


# --- Cycle 4: iframe-resizer / Gradio template CDN ---


_SAMPLE_INDEX_HTML = b"""<!doctype html>
<html>
  <head>
    <link rel="preconnect" href="https://fonts.googleapis.com" />
    <link
      rel="preconnect"
      href="https://fonts.gstatic.com"
      crossorigin="anonymous"
    />
    <script
      src="https://cdnjs.cloudflare.com/ajax/libs/iframe-resizer/4.3.1/iframeResizer.contentWindow.min.js"
      async
    ></script>
    <title>app</title>
  </head>
  <body></body>
</html>
"""


def test_served_index_html_has_no_cdnjs_iframe_resizer():
    rewritten = rewrite_html_for_offline(_SAMPLE_INDEX_HTML)
    assert b"cdnjs.cloudflare.com" not in rewritten
    assert b"fonts.googleapis.com" not in rewritten
    assert b"fonts.gstatic.com" not in rewritten
    # Vendored script is inlined
    assert b"iFrame Resizer" in rewritten or b"iframeResizer" in rewritten
    assert b"</head>" in rewritten


def test_vendored_iframe_resizer_file_exists_and_loads():
    js = load_iframe_resizer_js()
    assert "iframe" in js.lower() or "iFrame" in js
    assert len(js) > 1000
