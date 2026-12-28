"""Input validation utilities for LinearSec laboratories."""

import re
import numpy as np


def sanitize_hill_text(text: str) -> str:
    """Keep only English A-Z letters and convert to uppercase."""
    if not isinstance(text, str):
        raise ValueError("متن ورودی باید از نوع رشته (string) باشد.")
    cleaned = re.sub(r"[^A-Za-z]", "", text).upper()
    if not cleaned:
        raise ValueError("متن ورودی باید حداقل شامل یک حرف الفبای انگلیسی (A-Z) باشد.")
    return cleaned


def validate_hill_key_shape(key_matrix: np.ndarray) -> np.ndarray:
    """Validate that the Hill cipher key is a 2x2 or 3x3 integer matrix."""
    arr = np.asarray(key_matrix)
    if arr.ndim != 2 or arr.shape[0] != arr.shape[1] or arr.shape[0] not in (2, 3):
        raise ValueError("ماتریس کلید باید مربعی با ابعاد 2×2 یا 3×3 باشد.")
    if not np.issubdtype(arr.dtype, np.integer):
        raise ValueError("تمامی درایه‌های ماتریس کلید باید عدد صحیح باشند.")
    return arr.astype(np.int64)


def validate_binary_string(bits: str, expected_length: int | None = None) -> np.ndarray:
    """Validate a binary string ('0' and '1') and return a 1D int64 array."""
    if not isinstance(bits, str) or not bits:
        raise ValueError("ورودی باینری نمی‌تواند خالی باشد.")
    if any(ch not in ("0", "1") for ch in bits):
        raise ValueError("رشته ورودی باید فقط شامل کاراکترهای '0' و '1' باشد.")
    if expected_length is not None and len(bits) != expected_length:
        raise ValueError(f"طول پیام باینری باید دقیقاً {expected_length} بیت باشد.")
    return np.array([int(ch) for ch in bits], dtype=np.int64)


def validate_gh_compatibility(G: np.ndarray, H: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Validate dimensions and orthogonality condition G * H^T = 0 (mod 2)."""
    G_arr = np.asarray(G, dtype=np.int64) % 2
    H_arr = np.asarray(H, dtype=np.int64) % 2

    if G_arr.ndim != 2 or H_arr.ndim != 2:
        raise ValueError("ماتریس‌های G و H باید دوبعدی باشند.")
    k, n_g = G_arr.shape
    r, n_h = H_arr.shape
    if n_g != n_h or r != (n_g - k):
        raise ValueError(
            f"ابعاد ماتریس‌ها سازگار نیست: G={G_arr.shape} و H={H_arr.shape}."
        )
    product = (G_arr @ H_arr.T) % 2
    if np.any(product != 0):
        raise ValueError("ماتریس‌های G و H شرط سازگاری G·Hᵀ ≡ 0 (mod 2) را برقرار نمی‌کنند.")
    return G_arr, H_arr


def validate_adjacency_matrix(A: np.ndarray) -> np.ndarray:
    """Validate that A is a square, symmetric, binary matrix with zero diagonal."""
    arr = np.asarray(A, dtype=np.int64)
    if arr.ndim != 2 or arr.shape[0] != arr.shape[1] or arr.shape[0] < 2:
        raise ValueError("ماتریس مجاورت باید مربعی و حداقل 2×2 باشد.")
    if not np.all((arr == 0) | (arr == 1)):
        raise ValueError("درایه‌های ماتریس مجاورت باید فقط 0 یا 1 باشند.")
    if np.any(np.diag(arr) != 0):
        raise ValueError("ماتریس مجاورت در گراف ساده نباید خودحلقه (قطر غیرصفر) داشته باشد.")
    if not np.array_equal(arr, arr.T):
        raise ValueError("ماتریس مجاورت برای گراف بدون جهت باید متقارن باشد (A = Aᵀ).")
    return arr
