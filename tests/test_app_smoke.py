"""Smoke tests for the LinearSec Streamlit application."""

from pathlib import Path

from streamlit.testing.v1 import AppTest

APP_PATH = str(Path(__file__).resolve().parent.parent / "app.py")

PAGES = [
    "صفحه اصلی",
    "شبیه‌ساز 1 · رمزنگاری هیل",
    "شبیه‌ساز 2 · تشخیص خطا",
    "شبیه‌ساز 3 · تحلیل شبکه",
]


def test_app_renders_all_pages_without_exceptions() -> None:
    """Verify that the home page and all three simulators render without errors."""
    at = AppTest.from_file(APP_PATH, default_timeout=15)
    at.run()
    assert not at.exception

    for page in PAGES:
        at.radio(key="current_page").set_value(page).run()
        assert not at.exception


def test_hill_presets_update_state_and_output() -> None:
    """Verify Hill Cipher preset buttons update session state and run cleanly."""
    at = AppTest.from_file(APP_PATH, default_timeout=15)
    at.run()
    at.radio(key="current_page").set_value(PAGES[1]).run()
    assert not at.exception

    at.button(key="hill_preset_3x3").click().run()
    assert not at.exception
    assert at.session_state["hill_size"] == 3
    assert at.session_state["hill_text"] == "ACT"

    at.button(key="hill_preset_invalid").click().run()
    assert not at.exception


def test_hamming_preset_sets_error_bits() -> None:
    """Verify Hamming(7,4) preset buttons update the corrupted bit positions."""
    at = AppTest.from_file(APP_PATH, default_timeout=15)
    at.run()
    at.radio(key="current_page").set_value(PAGES[2]).run()
    assert not at.exception

    at.button(key="ham_preset_2bit").click().run()
    assert not at.exception
    assert at.session_state["ham_err"] == [2, 5]


def test_network_manual_editor_has_all_edges_and_runs() -> None:
    """Verify the manual edge editor displays all 10 undirected edges and updates cleanly."""
    at = AppTest.from_file(APP_PATH, default_timeout=15)
    at.run()
    at.radio(key="current_page").set_value(PAGES[3]).run()
    assert not at.exception

    at.radio(key="net_mode").set_value("ویرایش دستی یال‌ها").run()
    assert not at.exception
    assert len(at.checkbox) == 10

    first_val = at.checkbox[0].value
    at.checkbox[0].set_value(not first_val).run()
    assert not at.exception
