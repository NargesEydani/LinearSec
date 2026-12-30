"""Laboratory 1: Matrix-Based Encryption (Hill Cipher over Z_26)."""

import math
from dataclasses import dataclass
from itertools import combinations
import numpy as np
from core.validation import sanitize_hill_text, validate_hill_key_shape
from core.matrix_operations import exact_int_determinant, mod_matrix_inverse

ALPHABET = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
SECURITY_NOTICE = (
    "Security Notice: Hill Cipher is a classical, educational cipher. Because it is "
    "completely linear, it is trivially broken by a Known-Plaintext Attack and is "
    "unsuitable for protecting real-world sensitive data."
)


@dataclass
class HillKeyReport:
    """Structured analysis report for a Hill Cipher key matrix in Z_26."""

    key: np.ndarray
    determinant: int
    det_mod_26: int
    gcd_with_26: int
    is_valid: bool
    det_inv: int | None = None
    inverse_key: np.ndarray | None = None


def analyze_hill_key(key_matrix: np.ndarray) -> HillKeyReport:
    """Validate a Hill Cipher key matrix in Z_26 and compute its modular inverse.

    Args:
        key_matrix: A 2x2 or 3x3 integer matrix.

    Returns:
        A ``HillKeyReport`` containing the determinant, ``det mod 26``,
        ``gcd(det mod 26, 26)``, validity flag, and (if valid) the modular inverse.

    Raises:
        ValueError: If ``key_matrix`` does not have a valid 2x2 or 3x3 integer shape.
    """
    K = validate_hill_key_shape(key_matrix)
    det = exact_int_determinant(K)
    det_mod = det % 26
    g = math.gcd(det_mod, 26)
    if g != 1:
        return HillKeyReport(
            key=K,
            determinant=det,
            det_mod_26=det_mod,
            gcd_with_26=g,
            is_valid=False,
        )
    inv_K, _, det_inv = mod_matrix_inverse(K, mod=26)
    return HillKeyReport(
        key=K,
        determinant=det,
        det_mod_26=det_mod,
        gcd_with_26=1,
        is_valid=True,
        det_inv=det_inv,
        inverse_key=inv_K,
    )


def _validate_pad_char(pad_char: str) -> str:
    """Validate the padding character used for incomplete Hill blocks.

    Args:
        pad_char: Candidate padding character.

    Returns:
        The validated single uppercase English letter.

    Raises:
        ValueError: If ``pad_char`` is not a single uppercase letter A-Z.
    """
    if (
        not isinstance(pad_char, str)
        or len(pad_char) != 1
        or not ("A" <= pad_char <= "Z")
    ):
        raise ValueError("pad_char must be a single uppercase English letter (A-Z).")
    return pad_char


def _text_to_blocks(
    text: str, block_size: int, pad_char: str = "X"
) -> tuple[str, list[np.ndarray], int]:
    """Sanitize, pad, and convert text into numeric column vectors over Z_26.

    Args:
        text: Input string to be partitioned.
        block_size: Length of each block vector (2 or 3).
        pad_char: Single uppercase English letter used for padding.

    Returns:
        A tuple ``(padded_text, blocks, pad_count)``.

    Raises:
        ValueError: If ``pad_char`` is invalid or ``block_size`` is not 2 or 3.
    """
    pad_char = _validate_pad_char(pad_char)
    if block_size not in (2, 3):
        raise ValueError("block_size must be 2 or 3 for Hill Cipher.")
    cleaned = sanitize_hill_text(text)
    remainder = len(cleaned) % block_size
    pad_count = (block_size - remainder) % block_size
    padded_text = cleaned + (pad_char * pad_count)

    blocks = []
    for i in range(0, len(padded_text), block_size):
        chunk = padded_text[i : i + block_size]
        vec = np.array([ord(ch) - ord("A") for ch in chunk], dtype=np.int64)
        blocks.append(vec)
    return padded_text, blocks, pad_count


def _blocks_to_text(blocks: list[np.ndarray]) -> str:
    """Convert a sequence of Z_26 numeric vectors back into an uppercase string.

    Args:
        blocks: List of 1D integer NumPy arrays representing letter indices.

    Returns:
        Concatenated uppercase alphabetic string.
    """
    chars = [ALPHABET[int(val) % 26] for vec in blocks for val in vec]
    return "".join(chars)


def _hill_step(idx: int, input_vec: np.ndarray, raw_product: np.ndarray, output_vec: np.ndarray) -> dict:
    """Build one block-level computation trace.

    Args:
        idx: One-based block index.
        input_vec: Input block vector over Z_26.
        raw_product: Integer matrix-vector product before reduction.
        output_vec: Result after reducing modulo 26.

    Returns:
        A dictionary describing the block transformation.
    """
    return {
        "block_index": idx,
        "input_chars": "".join(ALPHABET[int(v)] for v in input_vec),
        "input_vector": input_vec.tolist(),
        "raw_product": raw_product.tolist(),
        "output_vector": output_vec.tolist(),
        "output_chars": "".join(ALPHABET[int(v)] for v in output_vec),
    }


def hill_encrypt(plaintext: str, key_matrix: np.ndarray, pad_char: str = "X") -> dict:
    """Encrypt plaintext using the Hill Cipher and record step-by-step traces.

    Args:
        plaintext: Input text to encrypt (non-alphabetic characters are stripped).
        key_matrix: A valid 2x2 or 3x3 integer key matrix invertible modulo 26.
        pad_char: Padding character appended when text length is not a multiple of
            the block size (defaults to ``'X'``).

    Returns:
        A dictionary containing ``mode``, ``padded_input``, ``pad_count``,
        ``output_text``, ``key_report``, ``steps``, and ``security_notice``.

    Raises:
        ValueError: If the key matrix is not invertible modulo 26, the plaintext
            contains no valid English letters, or ``pad_char`` is invalid.
    """
    key_report = analyze_hill_key(key_matrix)
    if not key_report.is_valid:
        raise ValueError(
            f"Invalid key matrix: determinant must be coprime with 26 "
            f"(got gcd(det(K) mod 26, 26) = {key_report.gcd_with_26})."
        )

    K = key_report.key % 26
    n = K.shape[0]
    padded_text, p_blocks, pad_count = _text_to_blocks(plaintext, n, pad_char)

    steps = []
    c_blocks = []
    for idx, P in enumerate(p_blocks):
        raw_product = K @ P
        C = raw_product % 26
        c_blocks.append(C)
        steps.append(_hill_step(idx + 1, P, raw_product, C))

    return {
        "mode": "encrypt",
        "padded_input": padded_text,
        "pad_count": pad_count,
        "output_text": _blocks_to_text(c_blocks),
        "key_report": key_report,
        "steps": steps,
        "security_notice": SECURITY_NOTICE,
    }


def hill_decrypt(ciphertext: str, key_matrix: np.ndarray) -> dict:
    """Decrypt Hill Cipher ciphertext and record step-by-step traces.

    Args:
        ciphertext: Encrypted text whose cleaned length is a multiple of the key size.
        key_matrix: The original 2x2 or 3x3 integer key matrix used for encryption.

    Returns:
        A dictionary containing ``mode``, ``output_text``, ``key_report``,
        ``steps``, and ``security_notice``.

    Raises:
        ValueError: If the key matrix is not invertible modulo 26 or the cleaned
            ciphertext length is not a multiple of the key block size.
    """
    key_report = analyze_hill_key(key_matrix)
    if not key_report.is_valid or key_report.inverse_key is None:
        raise ValueError(
            f"Invalid key matrix: no modular inverse exists modulo 26 "
            f"(got gcd(det(K) mod 26, 26) = {key_report.gcd_with_26})."
        )

    K_inv = key_report.inverse_key
    n = K_inv.shape[0]
    cleaned = sanitize_hill_text(ciphertext)
    if len(cleaned) % n != 0:
        raise ValueError(
            f"Invalid ciphertext length: cleaned length ({len(cleaned)}) must be a multiple of block size ({n})."
        )

    _, c_blocks, _ = _text_to_blocks(cleaned, n)
    steps = []
    p_blocks = []
    for idx, C in enumerate(c_blocks):
        raw_product = K_inv @ C
        P = raw_product % 26
        p_blocks.append(P)
        steps.append(_hill_step(idx + 1, C, raw_product, P))

    return {
        "mode": "decrypt",
        "output_text": _blocks_to_text(p_blocks),
        "key_report": key_report,
        "steps": steps,
        "security_notice": SECURITY_NOTICE,
    }


def recover_hill_key(
    known_plaintext: str,
    known_ciphertext: str,
    key_size: int = 2,
) -> dict:
    """Recover a Hill Cipher key matrix from known plaintext/ciphertext pairs.

    This implements the educational Known-Plaintext Attack against the Hill
    Cipher: for an ``n x n`` key, ``n`` linearly independent plaintext blocks
    form a matrix ``P`` and the matching ciphertext blocks form ``C``, so
    ``K = C * P^-1 (mod 26)``. The function searches combinations of available
    blocks until it finds an invertible plaintext block matrix and verifies the
    recovered key against every known block.

    Args:
        known_plaintext: Known plaintext string (sanitized like encryption input).
        known_ciphertext: Matching ciphertext string of the same cleaned length.
        key_size: Key matrix dimension, either 2 or 3.

    Returns:
        A dictionary with ``key``, ``key_report``, ``blocks_used`` (one-based),
        ``verified_blocks``, ``plaintext_blocks``, and ``ciphertext_blocks``.

    Raises:
        ValueError: If ``key_size`` is invalid, the inputs are too short or have
            mismatched lengths, or no invertible block combination exists.
    """
    if key_size not in (2, 3):
        raise ValueError("key_size must be 2 or 3.")
    p_clean = sanitize_hill_text(known_plaintext)
    c_clean = sanitize_hill_text(known_ciphertext)
    if len(p_clean) != len(c_clean):
        raise ValueError(
            f"Known plaintext and ciphertext lengths differ after sanitization "
            f"({len(p_clean)} vs {len(c_clean)})."
        )
    if len(p_clean) % key_size != 0:
        raise ValueError(
            f"Known text length ({len(p_clean)}) must be a multiple of key size ({key_size})."
        )
    p_blocks = [
        np.array([ord(ch) - ord("A") for ch in p_clean[i : i + key_size]], dtype=np.int64)
        for i in range(0, len(p_clean), key_size)
    ]
    c_blocks = [
        np.array([ord(ch) - ord("A") for ch in c_clean[i : i + key_size]], dtype=np.int64)
        for i in range(0, len(c_clean), key_size)
    ]
    block_count = len(p_blocks)
    if block_count < key_size:
        raise ValueError(
            f"At least {key_size} blocks ({key_size * key_size} letters) of known text are required."
        )

    for combo in combinations(range(block_count), key_size):
        P_mat = np.column_stack([p_blocks[i] for i in combo])
        try:
            P_inv, _, _ = mod_matrix_inverse(P_mat, mod=26)
        except ValueError:
            continue
        C_mat = np.column_stack([c_blocks[i] for i in combo])
        candidate = (C_mat @ P_inv) % 26
        if all(
            np.array_equal((candidate @ p_blocks[i]) % 26, c_blocks[i])
            for i in range(block_count)
        ):
            report = analyze_hill_key(candidate)
            return {
                "key": candidate.astype(np.int64),
                "key_report": report,
                "blocks_used": [i + 1 for i in combo],
                "verified_blocks": block_count,
                "plaintext_blocks": block_count,
                "ciphertext_blocks": block_count,
            }

    raise ValueError(
        "Could not recover a key: the known plaintext blocks do not contain "
        f"{key_size} linearly independent blocks modulo 26."
    )
