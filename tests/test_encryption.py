import numpy as np
import pytest
from modules.encryption import analyze_hill_key, hill_encrypt, hill_decrypt


def test_hill_2x2_tdd_example():
    K = np.array([[3, 3], [2, 5]], dtype=np.int64)
    enc = hill_encrypt("HI", K)
    assert enc["output_text"] == "TC"

    dec = hill_decrypt("TC", K)
    assert dec["output_text"] == "HI"

    inv_K = enc["key_report"].inverse_key
    assert np.array_equal((K @ inv_K) % 26, np.eye(2, dtype=np.int64))


def test_hill_3x3_roundtrip():
    K = np.array([[6, 24, 1], [13, 16, 10], [20, 17, 15]], dtype=np.int64)
    enc = hill_encrypt("ACT", K)
    assert enc["output_text"] == "POH"
    dec = hill_decrypt(enc["output_text"], K)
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
