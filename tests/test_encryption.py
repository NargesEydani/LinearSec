import numpy as np
import pytest

from core.validation import sanitize_hill_text
from modules.encryption import analyze_hill_key, hill_decrypt, hill_encrypt

KEY_2X2 = np.array([[3, 3], [2, 5]], dtype=np.int64)
KEY_3X3 = np.array([[6, 24, 1], [13, 16, 10], [20, 17, 15]], dtype=np.int64)


def test_hill_2x2_tdd_example():
    enc = hill_encrypt("HI", KEY_2X2)
    assert enc["output_text"] == "TC"

    dec = hill_decrypt("TC", KEY_2X2)
    assert dec["output_text"] == "HI"

    inv_K = enc["key_report"].inverse_key
    assert np.array_equal((KEY_2X2 @ inv_K) % 26, np.eye(2, dtype=np.int64))


def test_hill_3x3_roundtrip():
    enc = hill_encrypt("ACT", KEY_3X3)
    assert enc["output_text"] == "POH"
    dec = hill_decrypt(enc["output_text"], KEY_3X3)
    assert dec["output_text"] == "ACT"


def test_hill_invalid_keys():
    # det = 2 (even -> gcd(2, 26) = 2)
    K_even = np.array([[2, 0], [0, 1]], dtype=np.int64)
    assert not analyze_hill_key(K_even).is_valid
    with pytest.raises(ValueError):
        hill_encrypt("HELLO", K_even)

    # det = 13 -> gcd(13, 26) = 13
    K_13 = np.array([[13, 0], [0, 1]], dtype=np.int64)
    assert not analyze_hill_key(K_13).is_valid
    with pytest.raises(ValueError):
        hill_decrypt("HI", K_13)


def test_hill_non_english_characters_are_stripped():
    # Persian letters, digits, spaces, and punctuation must be removed.
    enc = hill_encrypt("سلام HI! 123 — hello", KEY_2X2)
    assert enc["pad_count"] == 1
    assert enc["padded_input"] == "HIHELLOX"

    expected = hill_encrypt("HIHELLO", KEY_2X2)
    assert enc["output_text"] == expected["output_text"]

    # Sanitization also applies to ciphertext before decryption.
    dec = hill_decrypt("T C! 123", KEY_2X2)
    assert dec["output_text"] == "HI"


def test_hill_text_without_english_letters_is_rejected():
    for text in ("", "   ", "۱۲۳۴۵", "سلام دنیا", "!@#$%^&*()"):
        with pytest.raises(ValueError):
            hill_encrypt(text, KEY_2X2)
        with pytest.raises(ValueError):
            sanitize_hill_text(text)


def test_hill_non_string_text_raises_type_error():
    with pytest.raises(TypeError):
        sanitize_hill_text(12345)
    with pytest.raises(TypeError):
        hill_encrypt(None, KEY_2X2)


def test_hill_lowercase_is_normalized_to_uppercase():
    assert sanitize_hill_text("hello-World 42") == "HELLOWORLD"
    assert hill_encrypt("hi", KEY_2X2)["output_text"] == hill_encrypt("HI", KEY_2X2)["output_text"]


@pytest.mark.parametrize(
    ("key", "text", "expected_padded", "expected_pad_count"),
    [
        (KEY_2X2, "HI", "HI", 0),
        (KEY_2X2, "HELLO", "HELLOX", 1),
        (KEY_2X2, "A", "AX", 1),
        (KEY_2X2, "ABC", "ABCX", 1),
        (KEY_3X3, "ACT", "ACT", 0),
        (KEY_3X3, "A", "AXX", 2),
        (KEY_3X3, "HI", "HIX", 1),
        (KEY_3X3, "ABCD", "ABCDXX", 2),
    ],
)
def test_hill_padding_rules_and_roundtrip(key, text, expected_padded, expected_pad_count):
    enc = hill_encrypt(text, key)
    assert enc["pad_count"] == expected_pad_count
    assert enc["padded_input"] == expected_padded
    assert len(enc["output_text"]) == len(expected_padded)
    assert len(enc["output_text"]) % key.shape[0] == 0

    dec = hill_decrypt(enc["output_text"], key)
    # Decryption cannot distinguish padding "X" characters from original text.
    assert dec["output_text"] == expected_padded


def test_hill_decrypt_rejects_ciphertext_with_invalid_block_length():
    with pytest.raises(ValueError):
        hill_decrypt("ABC", KEY_2X2)
    with pytest.raises(ValueError):
        hill_decrypt("ABCD", KEY_3X3)


def test_hill_negative_key_entries_are_reduced_modulo_26():
    K_negative = np.array([[-1, 0], [0, 1]], dtype=np.int64)
    report = analyze_hill_key(K_negative)
    assert report.is_valid
    assert report.determinant == -1
    assert report.det_mod_26 == 25
    assert np.array_equal(report.inverse_key, np.array([[25, 0], [0, 1]]))

    enc = hill_encrypt("HI", K_negative)
    assert enc["output_text"] == "TI"
    assert hill_decrypt(enc["output_text"], K_negative)["output_text"] == "HI"
