"""Exact integer and linear algebra operations for Z_26, GF(2), and graphs."""

import math
import numpy as np


def exact_int_determinant(matrix: np.ndarray) -> int:
    """Compute the exact integer determinant of a 2x2 or 3x3 matrix.

    Uses pure Python integer arithmetic to avoid floating-point rounding errors.

    Args:
        matrix: A square 2x2 or 3x3 NumPy array of integers.

    Returns:
        The exact integer determinant of ``matrix``.

    Raises:
        ValueError: If ``matrix`` is not 2x2 or 3x3.
    """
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
    raise ValueError(
        f"Exact integer determinant is only supported for 2x2 and 3x3 matrices, got {n}x{n}."
    )


def exact_int_adjugate(matrix: np.ndarray) -> np.ndarray:
    """Compute the exact integer adjugate (transpose of the cofactor matrix).

    Args:
        matrix: A square 2x2 or 3x3 NumPy array of integers.

    Returns:
        A 2D ``int64`` NumPy array containing the exact adjugate of ``matrix``.

    Raises:
        ValueError: If ``matrix`` is not 2x2 or 3x3.
    """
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

    raise ValueError(
        f"Exact integer adjugate is only supported for 2x2 and 3x3 matrices, got {n}x{n}."
    )


def mod_matrix_inverse(matrix: np.ndarray, mod: int = 26) -> tuple[np.ndarray, int, int]:
    """Compute the modular inverse of a 2x2 or 3x3 integer matrix.

    Args:
        matrix: A square 2x2 or 3x3 NumPy array of integers.
        mod: Positive integer modulus (defaults to 26).

    Returns:
        A tuple ``(inv_matrix, det_mod, det_inv)`` where ``inv_matrix`` is the
        modular inverse ``int64`` NumPy array, ``det_mod`` is ``det(matrix) % mod``,
        and ``det_inv`` is the modular multiplicative inverse of ``det_mod``.

    Raises:
        ValueError: If ``matrix`` is not invertible modulo ``mod`` (i.e.,
            ``gcd(det(matrix) % mod, mod) != 1``).
    """
    det = exact_int_determinant(matrix)
    det_mod = det % mod
    g = math.gcd(det_mod, mod)
    if g != 1:
        raise ValueError(
            f"Matrix is not invertible modulo {mod}: det(K)={det}, "
            f"det(K) mod {mod}={det_mod}, gcd({det_mod}, {mod})={g} != 1."
        )
    det_inv = pow(det_mod, -1, mod)
    adj = exact_int_adjugate(matrix)
    inv_matrix = (det_inv * adj) % mod
    return inv_matrix.astype(np.int64), det_mod, det_inv


def gf2_matmul(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Multiply two arrays over the finite field GF(2).

    Args:
        A: Left-hand operand array.
        B: Right-hand operand array with compatible inner dimension.

    Returns:
        A NumPy ``int64`` array representing ``(A @ B) % 2``.
    """
    return (np.asarray(A, dtype=np.int64) @ np.asarray(B, dtype=np.int64)) % 2


def compute_degree_and_laplacian(A: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute the degree vector, degree matrix, and graph Laplacian.

    Args:
        A: Symmetric binary adjacency matrix of shape ``(n, n)``.

    Returns:
        A tuple ``(degrees, D, L)`` where ``degrees`` is the 1D degree vector,
        ``D`` is the diagonal degree matrix, and ``L = D - A`` is the Laplacian.
    """
    degrees = np.sum(A, axis=1, dtype=np.int64)
    D = np.diag(degrees)
    L = D - A
    return degrees, D, L


def frobenius_norm(matrix: np.ndarray) -> float:
    """Compute the Frobenius norm of a matrix.

    Args:
        matrix: A 2D numerical NumPy array.

    Returns:
        The Frobenius norm ``||matrix||_F`` as a float.
    """
    return float(np.linalg.norm(matrix, ord="fro"))
