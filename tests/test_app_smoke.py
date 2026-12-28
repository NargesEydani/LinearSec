from pathlib import Path

from streamlit.testing.v1 import AppTest

APP_PATH = Path(__file__).resolve().parents[1] / "app.py"
PAGES = [
    "خانه",
    "آزمایشگاه 1 · رمزنگاری هیل",
    "آزمایشگاه 2 · تشخیص خطا",
    "آزمایشگاه 3 · تحلیل شبکه",
]


def _new_app() -> AppTest:
    at = AppTest.from_file(str(APP_PATH), default_timeout=30)
    at.run()
    return at


def test_app_renders_all_pages_without_exceptions():
    at = _new_app()
    assert not at.exception
    for page in PAGES[1:]:
        at.sidebar.radio[0].set_value(page).run()
        assert not at.exception


def test_hill_presets_update_state_and_output():
    at = _new_app()
    at.sidebar.radio[0].set_value(PAGES[1]).run()

    invalid_button = next(b for b in at.button if "کلید نامعتبر" in b.label)
    invalid_button.click().run()
    assert not at.exception
    # With an invalid key no result code block is produced.
    assert all(code.value != "POH" for code in at.code)

    valid_3x3_button = next(b for b in at.button if "معتبر 3×3" in b.label)
    valid_3x3_button.click().run()
    assert not at.exception
    assert any(code.value == "POH" for code in at.code)


def test_hamming_preset_sets_error_bits():
    at = _new_app()
    at.sidebar.radio[0].set_value(PAGES[2]).run()
    two_bit_button = next(b for b in at.button if "2 بیتی" in b.label)
    two_bit_button.click().run()
    assert not at.exception
    assert at.pills[0].value == [2, 5]


def test_network_manual_editor_has_all_edges_and_runs():
    at = _new_app()
    at.sidebar.radio[0].set_value(PAGES[3]).run()
    mode_radio = next(r for r in at.radio if "روش تعیین" in r.label)
    mode_radio.set_value("ویرایش دستی یال‌ها").run()
    assert not at.exception
    # 5 nodes -> C(5, 2) = 10 undirected edges.
    assert len(at.checkbox) == 10
    at.checkbox[0].check().run()
    assert not at.exception
