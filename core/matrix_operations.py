"""Exact integer and linear algebra operations for Z_26, GF(2), and graphs."""

import math
import numpy as np


def _as_square_integer_matrix(matrix: np.ndarray) -> np.ndarray:
    """Convert input to a validated square integer NumPy array.

    Args:
        matrix: Candidate square integer matrix.

    Returns:
        A 2D ``int64`` NumPy array.

    Raises:
        ValueError: If the input is not a non-empty square integer matrix.
    """
    arr = np.asarray(matrix)
    if arr.ndim != 2 or arr.shape[0] != arr.shape[1] or arr.shape[0] == 0:
        raise ValueError("Matrix must be a non-empty square matrix.")
    if not np.issubdtype(arr.dtype, np.integer):
        raise ValueError("Matrix entries must be integers.")
    return arr.astype(np.int64, copy=False)


def exact_int_determinant(matrix: np.ndarray) -> int:
    """Compute the exact integer determinant of a square integer matrix.

    For 2x2 and 3x3 matrices the closed-form formulas are used. Larger
    matrices are handled with the fraction-free Bareiss algorithm, so no
    floating-point rounding is introduced for any supported size.

    Args:
        matrix: A non-empty square NumPy array of integers.

    Returns:
        The exact integer determinant of ``matrix``.

    Raises:
        ValueError: If ``matrix`` is not a non-empty square integer matrix.
    """
    arr = _as_square_integer_matrix(matrix)
    n = arr.shape[0]
    m = [[int(arr[i, j]) for j in range(n)] for i in range(n)]

    if n == 1:
        return m[0][0]
    if n == 2:
        return m[0][0] * m[1][1] - m[0][1] * m[1][0]
    if n == 3:
        return (
            m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
            - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
            + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
        )

    # Fraction-free Bareiss elimination for n >= 4.
    sign = 1
    previous_pivot = 1
    for k in range(n - 1):
        if m[k][k] == 0:
            swap_row = next((r for r in range(k + 1, n) if m[r][k] != 0), None)
            if swap_row is None:
                return 0
            m[k], m[swap_row] = m[swap_row], m[k]
            sign = -sign
        pivot = m[k][k]
        for i in range(k + 1, n):
            for j in range(k + 1, n):
                m[i][j] = (m[i][j] * pivot - m[i][k] * m[k][j]) // previous_pivot
        for i in range(k + 1, n):
            m[i][k] = 0
        previous_pivot = pivot
    return sign * m[n - 1][n - 1]


def exact_int_adjugate(matrix: np.ndarray) -> np.ndarray:
    """Compute the exact integer adjugate (transpose of the cofactor matrix).

    Args:
        matrix: A non-empty square NumPy array of integers.

    Returns:
        A 2D ``int64`` NumPy array containing the exact adjugate of ``matrix``.
        The adjugate of a 1x1 matrix is ``[[1]]`` by convention.

    Raises:
        ValueError: If ``matrix`` is not a non-empty square integer matrix.
    """
    arr = _as_square_integer_matrix(matrix)
    n = arr.shape[0]
    if n == 1:
        return np.ones((1, 1), dtype=np.int64)

    cofactors = np.zeros((n, n), dtype=np.int64)
    for r in range(n):
        for c in range(n):
            minor = np.delete(np.delete(arr, r, axis=0), c, axis=1)
            cofactors[r, c] = ((-1) ** (r + c)) * exact_int_determinant(minor)
    return cofactors.T.astype(np.int64)


def mod_matrix_inverse(matrix: np.ndarray, mod: int = 26) -> tuple[np.ndarray, int, int]:
    """Compute the modular inverse of a square integer matrix.

    Works for any square integer matrix whose determinant is coprime with
    ``mod``, using the exact adjugate and the modular inverse of the
    determinant.

    Args:
        matrix: A square NumPy array of integers.
        mod: Positive integer modulus (defaults to 26).

    Returns:
        A tuple ``(inv_matrix, det_mod, det_inv)`` where ``inv_matrix`` is the
        modular inverse ``int64`` NumPy array, ``det_mod`` is ``det(matrix) % mod``,
        and ``det_inv`` is the modular multiplicative inverse of ``det_mod``.

    Raises:
        ValueError: If ``mod < 2`` or ``matrix`` is not invertible modulo ``mod``
            (i.e., ``gcd(det(matrix) % mod, mod) != 1``).
    """
    if not isinstance(mod, (int, np.integer)) or int(mod) < 2:
        raise ValueError("Modulus must be an integer greater than or equal to 2.")
    mod = int(mod)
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


def gf2_rank(matrix: np.ndarray) -> int:
    """Compute the rank of a binary matrix over GF(2).

    Args:
        matrix: A 2D array-like whose entries are reduced modulo 2.

    Returns:
        The matrix rank over GF(2) as a Python integer.

    Raises:
        ValueError: If ``matrix`` is not two-dimensional.
    """
    arr = np.asarray(matrix, dtype=np.int64) % 2
    if arr.ndim != 2:
        raise ValueError("GF(2) rank requires a 2D matrix.")
    rows, cols = arr.shape
    rank = 0
    for col in range(cols):
        pivot = next((r for r in range(rank, rows) if arr[r, col] == 1), None)
        if pivot is None:
            continue
        if pivot != rank:
            arr[[rank, pivot]] = arr[[pivot, rank]]
        for r in range(rows):
            if r != rank and arr[r, col] == 1:
                arr[r] = (arr[r] + arr[rank]) % 2
        rank += 1
        if rank == rows:
            break
    return int(rank)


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
