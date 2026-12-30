"""Input validation utilities for LinearSec laboratories."""

import re
import numpy as np


def sanitize_hill_text(text: str) -> str:
    """Remove non-alphabetic characters and convert input text to uppercase.

    Args:
        text: Raw plaintext or ciphertext string provided by the user.

    Returns:
        A non-empty uppercase string containing only English letters (A-Z).

    Raises:
        TypeError: If ``text`` is not a string.
        ValueError: If ``text`` contains no English alphabetic characters.
    """
    if not isinstance(text, str):
        raise TypeError("Input text must be a string.")
    cleaned = re.sub(r"[^A-Za-z]", "", text).upper()
    if not cleaned:
        raise ValueError("Input text must contain at least one English letter (A-Z).")
    return cleaned


def validate_hill_key_shape(key_matrix: np.ndarray) -> np.ndarray:
    """Validate that a Hill Cipher key matrix is a 2x2 or 3x3 integer matrix.

    Args:
        key_matrix: Candidate key matrix as a NumPy array or array-like object.

    Returns:
        A 2D NumPy array of ``int64`` values with shape ``(2, 2)`` or ``(3, 3)``.

    Raises:
        ValueError: If the matrix is not 2x2 or 3x3, or contains non-integer values.
    """
    arr = np.asarray(key_matrix)
    if arr.ndim != 2 or arr.shape[0] != arr.shape[1] or arr.shape[0] not in (2, 3):
        raise ValueError("Invalid key matrix shape: must be a square 2x2 or 3x3 matrix.")
    if not np.issubdtype(arr.dtype, np.integer):
        raise ValueError("Invalid key matrix entries: all elements must be integers.")
    return arr.astype(np.int64)


def validate_binary_string(bits: str, expected_length: int | None = None) -> np.ndarray:
    """Validate a binary string and convert it into a 1D integer array.

    Args:
        bits: String consisting solely of ``'0'`` and ``'1'`` characters.
        expected_length: Optional required length of the binary string.

    Returns:
        A 1D NumPy ``int64`` array of binary values (0 and 1).

    Raises:
        ValueError: If ``bits`` is empty, contains non-binary characters, or does not
            match ``expected_length``.
    """
    if not isinstance(bits, str) or not bits:
        raise ValueError("Binary input must be a non-empty string.")
    if any(ch not in ("0", "1") for ch in bits):
        raise ValueError("Binary input must contain only '0' and '1' characters.")
    if expected_length is not None and len(bits) != expected_length:
        raise ValueError(
            f"Invalid binary message length: expected {expected_length} bits, got {len(bits)}."
        )
    return np.array([int(ch) for ch in bits], dtype=np.int64)


def validate_gh_compatibility(G: np.ndarray, H: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Validate dimensions and orthogonality of generator and parity-check matrices.

    Verifies that ``G`` has shape ``(k, n)``, ``H`` has shape ``(n - k, n)``, and
    ``G @ H.T == 0 (mod 2)``.

    Args:
        G: Generator matrix of shape ``(k, n)`` over GF(2).
        H: Parity-check matrix of shape ``(n - k, n)`` over GF(2).

    Returns:
        A tuple ``(G_arr, H_arr)`` of validated ``int64`` NumPy arrays reduced modulo 2.

    Raises:
        ValueError: If matrices are not 2D, have incompatible shapes, or fail the
            orthogonality condition ``G * H^T = 0 (mod 2)``.
    """
    G_arr = np.asarray(G, dtype=np.int64) % 2
    H_arr = np.asarray(H, dtype=np.int64) % 2

    if G_arr.ndim != 2 or H_arr.ndim != 2:
        raise ValueError("Generator matrix G and parity-check matrix H must be 2D arrays.")
    k, n_g = G_arr.shape
    r, n_h = H_arr.shape
    if n_g != n_h or r != (n_g - k):
        raise ValueError(
            f"Incompatible matrix dimensions: G has shape {G_arr.shape} and H has shape {H_arr.shape}."
        )
    product = (G_arr @ H_arr.T) % 2
    if np.any(product != 0):
        raise ValueError(
            "Incompatible G and H matrices: orthogonality condition G * H^T = 0 (mod 2) is not satisfied."
        )
    return G_arr, H_arr


def validate_adjacency_matrix(A: np.ndarray) -> np.ndarray:
    """Validate an undirected simple graph adjacency matrix.

    Args:
        A: Candidate adjacency matrix as a NumPy array or array-like object.

    Returns:
        A validated 2D ``int64`` NumPy array representing a symmetric binary adjacency
        matrix with a zero diagonal.

    Raises:
        ValueError: If ``A`` is not square with size at least 2x2, contains non-binary
            or non-finite values, has non-zero diagonal entries, or is not symmetric.
    """
    raw = np.asarray(A)
    if not (
        np.issubdtype(raw.dtype, np.integer)
        or np.issubdtype(raw.dtype, np.bool_)
        or np.issubdtype(raw.dtype, np.floating)
    ):
        raise ValueError("Adjacency matrix entries must be numeric binary values (0 or 1).")
    if raw.ndim != 2 or raw.shape[0] != raw.shape[1] or raw.shape[0] < 2:
        raise ValueError("Adjacency matrix must be a square matrix of size at least 2x2.")
    if np.issubdtype(raw.dtype, np.floating):
        if not np.all(np.isfinite(raw)):
            raise ValueError("Adjacency matrix entries must be finite binary values (0 or 1).")
        if not np.all((raw == 0) | (raw == 1)):
            raise ValueError("Adjacency matrix entries must be binary (0 or 1).")
    else:
        if not np.all((raw == 0) | (raw == 1)):
            raise ValueError("Adjacency matrix entries must be binary (0 or 1).")
    arr = raw.astype(np.int64)
    if np.any(np.diag(arr) != 0):
        raise ValueError("Simple graph adjacency matrix cannot contain self-loops (non-zero diagonal).")
    if not np.array_equal(arr, arr.T):
        raise ValueError("Adjacency matrix for an undirected graph must be symmetric (A = A^T).")
    return arr


def validate_node_names(node_names: list[str] | None, count: int) -> list[str]:
    """Validate optional node labels for a network of ``count`` nodes.

    Args:
        node_names: Optional list of node labels. When ``None``, default labels
            ``Node-1``, ``Node-2``, ... are generated.
        count: Expected number of nodes.

    Returns:
        A list of ``count`` non-empty, distinct string labels.

    Raises:
        ValueError: If ``node_names`` is provided with the wrong length, contains
            empty labels, or contains duplicate labels. Also raised if ``count < 2``.
    """
    if count < 2:
        raise ValueError("A network must contain at least 2 nodes.")
    if node_names is None:
        return [f"Node-{i + 1}" for i in range(count)]
    if not isinstance(node_names, (list, tuple)):
        raise ValueError("node_names must be a list or tuple of strings.")
    labels = [str(name).strip() for name in node_names]
    if len(labels) != count:
        raise ValueError(
            f"Node label count mismatch: expected {count} labels, got {len(labels)}."
        )
    if any(not label for label in labels):
        raise ValueError("Node labels must be non-empty strings.")
    if len(set(labels)) != len(labels):
        raise ValueError("Node labels must be unique.")
    return labels
