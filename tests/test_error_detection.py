import numpy as np
import pytest
from modules.error_detection import (
    HAMMING_7_4_G,
    HAMMING_7_4_H,
    run_linear_block_code,
)


def test_hamming_orthogonality():
    assert np.all((HAMMING_7_4_G @ HAMMING_7_4_H.T) % 2 == 0)


def test_hamming_no_error():
    res = run_linear_block_code("1011")
    assert res["codeword"].tolist() == [1, 0, 1, 1, 0, 1, 0]
    assert res["error_detected"] is False
    assert res["syndrome"].tolist() == [0, 0, 0]


@pytest.mark.parametrize("bit_pos", [1, 2, 3, 4, 5, 6, 7])
def test_hamming_all_single_bit_errors(bit_pos):
    res = run_linear_block_code("1011", error_positions=[bit_pos])
    assert res["error_detected"] is True
    assert res["located_bit_position"] == bit_pos
    assert np.array_equal(res["corrected_codeword"], res["codeword"])
    assert res["recovered_message"].tolist() == [1, 0, 1, 1]


def test_invalid_binary_input():
    with pytest.raises(ValueError):
        run_linear_block_code("1021")
