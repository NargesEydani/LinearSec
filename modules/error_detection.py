"""Laboratory 2: Error Detection & Correction via Linear Block Codes over GF(2)."""

import numpy as np
from core.validation import validate_binary_string, validate_gh_compatibility
from core.matrix_operations import gf2_matmul

# Standard Systematic Hamming(7, 4) Matrices
HAMMING_7_4_G = np.array(
    [
        [1, 0, 0, 0, 1, 1, 0],
        [0, 1, 0, 0, 1, 0, 1],
        [0, 0, 1, 0, 0, 1, 1],
        [0, 0, 0, 1, 1, 1, 1],
    ],
    dtype=np.int64,
)

HAMMING_7_4_H = np.array(
    [
        [1, 1, 0, 1, 1, 0, 0],
        [1, 0, 1, 1, 0, 1, 0],
        [0, 1, 1, 1, 0, 0, 1],
    ],
    dtype=np.int64,
)

SCIENTIFIC_NOTE = (
    "نکته علمی: سندروم صفر (s = 0) تضمین قطعی نبود خطا نیست؛ زیرا اگر بردار خطا خود "
    "یک کلمه کد معتبر غیرصفر باشد، پنهان می‌ماند. همچنین کدهای بلوکی خطی برای مقابله با "
    "نویز کانال طراحی شده‌اند و جایگزین احراز اصالت رمزنگاری (مانند HMAC) نیستند."
)


def supports_single_bit_correction(H: np.ndarray) -> bool:
    """True iff all columns of H are non-zero and pairwise distinct (d_min >= 3)."""
    cols = [tuple(H[:, j].tolist()) for j in range(H.shape[1])]
    has_zero_col = any(all(v == 0 for v in col) for col in cols)
    return (not has_zero_col) and (len(set(cols)) == len(cols))


def run_linear_block_code(
    message_bits: str,
    error_positions: list[int] | None = None,
    G: np.ndarray = HAMMING_7_4_G,
    H: np.ndarray = HAMMING_7_4_H,
) -> dict:
    """
    Encode message m -> c = mG (mod 2), optionally flip bits at 1-based `error_positions`,
    compute syndrome s = Hr^T (mod 2), and attempt single-bit correction if supported.
    """
    G_mat, H_mat = validate_gh_compatibility(G, H)
    k, n = G_mat.shape
    m = validate_binary_string(message_bits, expected_length=k)

    # Step 1: Encoding
    codeword = gf2_matmul(m, G_mat)

    # Step 2: Channel Error Simulation (1-based indices)
    error_vec = np.zeros(n, dtype=np.int64)
    for pos in error_positions or []:
        if not (1 <= pos <= n):
            raise ValueError(f"موقعیت خطا باید بین 1 تا {n} باشد (مقدار نامعتبر: {pos}).")
        error_vec[pos - 1] ^= 1

    received = (codeword + error_vec) % 2

    # Step 3: Syndrome Calculation
    syndrome = gf2_matmul(H_mat, received)
    error_detected = bool(np.any(syndrome != 0))

    # Step 4: Single-bit Error Localization & Correction
    can_correct = supports_single_bit_correction(H_mat)
    corrected_codeword = received.copy()
    located_bit_pos: int | None = None

    if error_detected and can_correct:
        for col_idx in range(n):
            if np.array_equal(H_mat[:, col_idx], syndrome):
                located_bit_pos = col_idx + 1  # 1-based index
                corrected_codeword[col_idx] ^= 1
                break

    return {
        "k": k,
        "n": n,
        "G": G_mat,
        "H": H_mat,
        "message": m,
        "codeword": codeword,
        "error_vector": error_vec,
        "received": received,
        "syndrome": syndrome,
        "error_detected": error_detected,
        "supports_single_bit_correction": can_correct,
        "located_bit_position": located_bit_pos,
        "corrected_codeword": corrected_codeword,
        "recovered_message": corrected_codeword[:k],
        "scientific_note": SCIENTIFIC_NOTE,
    }
