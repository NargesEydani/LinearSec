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
    "Scientific Note: A zero syndrome (s = 0) does not guarantee error-free transmission, "
    "as a non-zero error vector that is itself a valid codeword will go undetected. "
    "Furthermore, linear block codes protect against random channel noise and do not "
    "replace cryptographic authentication mechanisms such as HMAC."
)


def supports_single_bit_correction(H: np.ndarray) -> bool:
    """Check whether a parity-check matrix supports unique single-bit error correction.

    A linear block code has minimum distance ``d_min >= 3`` (and thus uniquely
    localizes any single-bit error) if and only if all columns of ``H`` are non-zero
    and pairwise distinct.

    Args:
        H: Parity-check matrix of shape ``(n - k, n)`` over GF(2).

    Returns:
        ``True`` if all columns of ``H`` are non-zero and distinct, ``False`` otherwise.
    """
    cols = [tuple(H[:, j].tolist()) for j in range(H.shape[1])]
    has_zero_col = any(all(v == 0 for v in col) for col in cols)
    return (not has_zero_col) and (len(set(cols)) == len(cols))


def build_syndrome_table(H: np.ndarray) -> dict:
    """Build the syndrome lookup table for a parity-check matrix over GF(2).

    Args:
        H: Parity-check matrix of shape ``(r, n)`` over GF(2).

    Returns:
        A dictionary with ``H`` (normalized copy), ``columns`` (one tuple per bit
        position, 1-based order), ``syndrome_to_bit`` mapping each non-zero column
        syndrome tuple to its first matching 1-based bit position, and
        ``unique_nonzero_columns`` indicating single-bit correction capability.

    Raises:
        ValueError: If ``H`` is not a 2D binary matrix with at least one row and column.
    """
    H_arr = np.asarray(H, dtype=np.int64) % 2
    if H_arr.ndim != 2 or H_arr.shape[0] < 1 or H_arr.shape[1] < 1:
        raise ValueError("Parity-check matrix H must be a non-empty 2D binary matrix.")
    columns = [tuple(int(v) for v in H_arr[:, j]) for j in range(H_arr.shape[1])]
    syndrome_to_bit: dict[tuple[int, ...], int] = {}
    for position, column in enumerate(columns, start=1):
        if any(column) and column not in syndrome_to_bit:
            syndrome_to_bit[column] = position
    return {
        "H": H_arr,
        "columns": columns,
        "syndrome_to_bit": syndrome_to_bit,
        "unique_nonzero_columns": supports_single_bit_correction(H_arr),
    }


def compute_minimum_distance(G: np.ndarray, max_message_bits: int = 12) -> int:
    """Compute the minimum Hamming distance of a binary linear code.

    Enumerates every non-zero message of a ``k``-bit message space and takes the
    minimum Hamming weight of the resulting non-zero codewords ``c = mG mod 2``.

    Args:
        G: Generator matrix of shape ``(k, n)`` over GF(2).
        max_message_bits: Safety limit on ``k`` because exhaustive enumeration is
            exponential in ``k`` (defaults to 12, i.e. at most 4095 codewords).

    Returns:
        The minimum distance ``d_min`` as an integer (0 if the code contains a
        non-zero message with an all-zero codeword, i.e. G is rank-deficient).

    Raises:
        ValueError: If ``G`` is not a 2D binary matrix, has ``k < 1``, or exceeds
            ``max_message_bits``.
    """
    G_arr = np.asarray(G, dtype=np.int64) % 2
    if G_arr.ndim != 2 or G_arr.shape[0] < 1 or G_arr.shape[1] < 1:
        raise ValueError("Generator matrix G must be a non-empty 2D binary matrix.")
    k = G_arr.shape[0]
    if k > max_message_bits:
        raise ValueError(
            f"Minimum distance enumeration supports at most {max_message_bits} message bits, got k={k}."
        )
    min_weight: int | None = None
    for value in range(1, 1 << k):
        message = np.array([(value >> bit) & 1 for bit in range(k)], dtype=np.int64)
        codeword = gf2_matmul(message, G_arr)
        weight = int(np.sum(codeword))
        if min_weight is None or weight < min_weight:
            min_weight = weight
            if min_weight == 0:
                break
    return int(min_weight) if min_weight is not None else 0


def run_linear_block_code(
    message_bits: str,
    error_positions: list[int] | None = None,
    G: np.ndarray = HAMMING_7_4_G,
    H: np.ndarray = HAMMING_7_4_H,
) -> dict:
    """Encode a binary message, simulate bit errors, and run syndrome decoding over GF(2).

    Computes ``c = mG (mod 2)``, flips bits at the 1-based ``error_positions``,
    evaluates ``s = Hr^T (mod 2)``, and performs single-bit error correction when
    supported by ``H``.

    Args:
        message_bits: Binary string of length ``k`` (4 bits for Hamming(7,4)).
        error_positions: Optional list of 1-based bit positions (1 to ``n``) to flip.
        G: Generator matrix of shape ``(k, n)`` over GF(2).
        H: Parity-check matrix of shape ``(n - k, n)`` over GF(2).

    Returns:
        A dictionary containing the matrices, original message, codeword, error vector,
        received vector, syndrome, detection/correction status (``correction_status``,
        ``error_weight``, ``minimum_distance``, ``corrected_codeword_valid`` and related
        flags), recovered message, and scientific note.

    Raises:
        ValueError: If ``G`` and ``H`` are incompatible, ``message_bits`` is invalid,
            or any entry in ``error_positions`` is outside ``[1, n]``.
    """
    G_mat, H_mat = validate_gh_compatibility(G, H)
    k, n = G_mat.shape
    m = validate_binary_string(message_bits, expected_length=k)

    # Step 1: Encoding
    codeword = gf2_matmul(m, G_mat)

    # Step 2: Channel Error Simulation (1-based indices; repeated indices cancel in GF(2))
    error_vec = np.zeros(n, dtype=np.int64)
    for pos in error_positions or []:
        if not (1 <= pos <= n):
            raise ValueError(
                f"Invalid error bit position {pos}: must be between 1 and {n}."
            )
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

    error_weight = int(np.sum(error_vec))
    corrected_codeword_valid = bool(
        np.all(gf2_matmul(H_mat, corrected_codeword) == 0)
    )

    if not error_detected:
        correction_status = "no_error" if error_weight == 0 else "undetected_error"
    elif located_bit_pos is None:
        correction_status = "uncorrectable"
    else:
        actual_error_at_located = int(error_vec[located_bit_pos - 1]) == 1
        if error_weight == 1 and actual_error_at_located:
            correction_status = "corrected"
        else:
            correction_status = "miscorrected"

    return {
        "k": k,
        "n": n,
        "G": G_mat,
        "H": H_mat,
        "message": m,
        "codeword": codeword,
        "codeword_weight": int(np.sum(codeword)),
        "error_vector": error_vec,
        "error_weight": error_weight,
        "received": received,
        "syndrome": syndrome,
        "syndrome_weight": int(np.sum(syndrome)),
        "error_detected": error_detected,
        "supports_single_bit_correction": can_correct,
        "located_bit_position": located_bit_pos,
        "corrected_codeword": corrected_codeword,
        "corrected_codeword_valid": corrected_codeword_valid,
        "correction_status": correction_status,
        "corrected": correction_status == "corrected",
        "miscorrected": correction_status == "miscorrected",
        "undetected_error": correction_status == "undetected_error",
        "uncorrectable": correction_status == "uncorrectable",
        "minimum_distance": compute_minimum_distance(G_mat),
        "recovered_message": corrected_codeword[:k],
        "scientific_note": SCIENTIFIC_NOTE,
    }
