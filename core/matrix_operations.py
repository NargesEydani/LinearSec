"""Exact integer and linear algebra operations for Z_26, GF(2), and graphs."""

import math
import numpy as np


def exact_int_determinant(matrix: np.ndarray) -> int:
    """Compute exact integer determinant for 2x2 or 3x3 matrices without floats."""
    n = matrix.shape[0]
    m = [[int(matrix[i, j]) for j in range(n)] for i in range(n)]

    if n == 2:
        return m[0][0] * m[1][1] - m[0][1] * m[1][0]
    if n == 3:
        return (
            m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
            - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
            + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
        )
    raise ValueError("محاسبه دترمینان دقیق فقط برای ماتریس‌های 2×2 و 3×3 پشتیبانی می‌شود.")


def exact_int_adjugate(matrix: np.ndarray) -> np.ndarray:
    """Compute exact integer adjugate (transpose of cofactor matrix) for 2x2 or 3x3."""
    n = matrix.shape[0]
    m = [[int(matrix[i, j]) for j in range(n)] for i in range(n)]

    if n == 2:
        return np.array([[m[1][1], -m[0][1]], [-m[1][0], m[0][0]]], dtype=np.int64)

    if n == 3:
        cofactors = np.zeros((3, 3), dtype=np.int64)
        for r in range(3):
            for c in range(3):
                minor = [
                    [m[i][j] for j in range(3) if j != c]
                    for i in range(3)
                    if i != r
                ]
                minor_det = minor[0][0] * minor[1][1] - minor[0][1] * minor[1][0]
                cofactors[r, c] = ((-1) ** (r + c)) * minor_det
        return cofactors.T

    raise ValueError("ماتریس الحاقی دقیق فقط برای ابعاد 2×2 و 3×3 پشتیبانی می‌شود.")


def mod_matrix_inverse(matrix: np.ndarray, mod: int = 26) -> tuple[np.ndarray, int, int]:
    """
    Compute modular inverse K^(-1) mod `mod`.
    Returns: (inverse_matrix, det_mod, det_inv)
    """
    det = exact_int_determinant(matrix)
    det_mod = det % mod
    if math.gcd(det_mod, mod) != 1:
        raise ValueError(
            f"ماتریس در پیمانه {mod} معکوس‌پذیر نیست: det(K)={det}، det mod {mod}={det_mod}، "
            f"gcd({det_mod}, {mod})={math.gcd(det_mod, mod)} ≠ 1."
        )
    det_inv = pow(det_mod, -1, mod)
    adj = exact_int_adjugate(matrix)
    inv_matrix = (det_inv * adj) % mod
    return inv_matrix.astype(np.int64), det_mod, det_inv


def gf2_matmul(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Matrix multiplication over the finite field GF(2)."""
    return (np.asarray(A, dtype=np.int64) @ np.asarray(B, dtype=np.int64)) % 2


def compute_degree_and_laplacian(A: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return degree vector d, diagonal degree matrix D, and Laplacian L = D - A."""
    degrees = np.sum(A, axis=1, dtype=np.int64)
    D = np.diag(degrees)
    L = D - A
    return degrees, D, L


def frobenius_norm(matrix: np.ndarray) -> float:
    """Compute the Frobenius norm ||M||_F."""
    return float(np.linalg.norm(matrix, ord="fro"))
