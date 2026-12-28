import numpy as np
import pytest

from modules.error_detection import (
    HAMMING_7_4_G,
    HAMMING_7_4_H,
    run_linear_block_code,
    supports_single_bit_correction,
)


def test_hamming_orthogonality():
    assert np.all((HAMMING_7_4_G @ HAMMING_7_4_H.T) % 2 == 0)


def test_hamming_columns_are_distinct_nonzero():
    assert supports_single_bit_correction(HAMMING_7_4_H) is True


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


def test_hamming_two_bit_error_is_detected_but_miscorrected():
    # A weight-2 error can never be a codeword (d_min = 3), so the syndrome is
    # non-zero; however, Hamming(7,4) still flips only one bit and miscorrects.
    res = run_linear_block_code("1011", error_positions=[2, 5])
    assert res["error_detected"] is True
    assert res["syndrome"].tolist() == [0, 0, 1]
    assert res["located_bit_position"] == 7  # syndrome matches column 7 of H
    assert np.array_equal(HAMMING_7_4_H[:, 6], res["syndrome"])
    assert not np.array_equal(res["corrected_codeword"], res["codeword"])
    assert res["recovered_message"].tolist() != [1, 0, 1, 1]
    # Only one bit of the received word was altered by the decoder.
    assert int(np.sum(res["corrected_codeword"] != res["received"])) == 1


@pytest.mark.parametrize(
    ("pos_a", "pos_b"),
    [(a, b) for a in range(1, 8) for b in range(a + 1, 8)],
)
def test_hamming_all_two_bit_errors_fail_to_correct(pos_a, pos_b):
    res = run_linear_block_code("1011", error_positions=[pos_a, pos_b])
    assert res["error_detected"] is True
    assert res["located_bit_position"] not in (None, pos_a, pos_b)
    assert res["recovered_message"].tolist() != [1, 0, 1, 1]
    assert int(np.sum(res["error_vector"])) == 2


def test_hamming_three_bit_codeword_error_has_zero_syndrome():
    # Flipping bits 1, 2, and 3 adds the valid codeword 1110000, so the
    # received vector is another valid codeword and the error goes undetected.
    res = run_linear_block_code("1011", error_positions=[1, 2, 3])
    assert res["error_detected"] is False
    assert res["syndrome"].tolist() == [0, 0, 0]
    assert res["located_bit_position"] is None
    assert np.array_equal(res["corrected_codeword"], res["received"])
    assert res["recovered_message"].tolist() == [0, 1, 0, 1]
    assert res["recovered_message"].tolist() != [1, 0, 1, 1]


def test_hamming_duplicate_error_positions_cancel_out():
    res = run_linear_block_code("1011", error_positions=[2, 2])
    assert res["error_vector"].tolist() == [0] * 7
    assert res["error_detected"] is False
    assert np.array_equal(res["received"], res["codeword"])


def test_hamming_invalid_error_positions_raise_value_error():
    for position in (0, 8, -1):
        with pytest.raises(ValueError):
            run_linear_block_code("1011", error_positions=[position])


def test_invalid_binary_input():
    with pytest.raises(ValueError):
        run_linear_block_code("1021")
    with pytest.raises(ValueError):
        run_linear_block_code("101")
    with pytest.raises(ValueError):
        run_linear_block_code("10111")
    with pytest.raises(ValueError):
        run_linear_block_code("")
