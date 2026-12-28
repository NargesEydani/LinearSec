"""Laboratory 1: Matrix-Based Encryption (Hill Cipher over Z_26)."""

import math
from dataclasses import dataclass
import numpy as np
from core.validation import sanitize_hill_text, validate_hill_key_shape
from core.matrix_operations import exact_int_determinant, mod_matrix_inverse

ALPHABET = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
SECURITY_NOTICE = (
    "هشدار علمی و امنیتی: Hill Cipher یک الگوریتم کلاسیک و صرفاً آموزشی است. "
    "به‌دلیل خطی بودن کامل، در برابر حمله متن آشکار معلوم (Known-Plaintext Attack) "
    "به‌سادگی شکسته می‌شود و برای حفاظت از داده‌های واقعی مناسب نیست."
)


@dataclass
class HillKeyReport:
    key: np.ndarray
    determinant: int
    det_mod_26: int
    gcd_with_26: int
    is_valid: bool
    det_inv: int | None = None
    inverse_key: np.ndarray | None = None


def analyze_hill_key(key_matrix: np.ndarray) -> HillKeyReport:
    """Check validity of a Hill Cipher key in Z_26 and compute its modular inverse."""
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
    chars = [ALPHABET[int(val) % 26] for vec in blocks for val in vec]
    return "".join(chars)


def hill_encrypt(plaintext: str, key_matrix: np.ndarray, pad_char: str = "X") -> dict:
    """Encrypt plaintext using Hill Cipher and return step-by-step trace."""
    key_report = analyze_hill_key(key_matrix)
    if not key_report.is_valid:
        raise ValueError(
            f"کلید نامعتبر است: gcd(det(K) mod 26, 26) = {key_report.gcd_with_26} ≠ 1."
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
    """Decrypt ciphertext using Hill Cipher and return step-by-step trace."""
    key_report = analyze_hill_key(key_matrix)
    if not key_report.is_valid or key_report.inverse_key is None:
        raise ValueError(
            f"کلید نامعتبر است و معکوس پیمانه‌ای ندارد: gcd = {key_report.gcd_with_26}."
        )

    K_inv = key_report.inverse_key
    n = K_inv.shape[0]
    cleaned = sanitize_hill_text(ciphertext)
    if len(cleaned) % n != 0:
        raise ValueError(f"طول متن رمزشده ({len(cleaned)}) باید مضربی از اندازه بلوک ({n}) باشد.")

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
