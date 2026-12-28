"""Laboratory 1: Matrix-Based Encryption (Hill Cipher over Z_26)."""

import math
from dataclasses import dataclass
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


def _text_to_blocks(text: str, block_size: int, pad_char: str = "X") -> tuple[str, list[np.ndarray], int]:
    """Sanitize, pad, and convert text into numeric column vectors over Z_26.

    Args:
        text: Input string to be partitioned.
        block_size: Length of each block vector (2 or 3).
        pad_char: Single uppercase English letter used for padding.

    Returns:
        A tuple ``(padded_text, blocks, pad_count)``.
    """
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
        ValueError: If the key matrix is not invertible modulo 26 or the plaintext
            contains no valid English letters.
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
        steps.append(
            {
                "block_index": idx + 1,
                "input_chars": "".join(ALPHABET[int(v)] for v in P),
                "input_vector": P.tolist(),
                "raw_product": raw_product.tolist(),
                "output_vector": C.tolist(),
                "output_chars": "".join(ALPHABET[int(v)] for v in C),
            }
        )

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
        steps.append(
            {
                "block_index": idx + 1,
                "input_chars": "".join(ALPHABET[int(v)] for v in C),
                "input_vector": C.tolist(),
                "raw_product": raw_product.tolist(),
                "output_vector": P.tolist(),
                "output_chars": "".join(ALPHABET[int(v)] for v in P),
            }
        )

    return {
        "mode": "decrypt",
        "output_text": _blocks_to_text(p_blocks),
        "key_report": key_report,
        "steps": steps,
        "security_notice": SECURITY_NOTICE,
    }
