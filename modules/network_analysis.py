"""Laboratory 3: Matrix-Based Network Structure & Anomaly Analysis."""

import numpy as np
from core.validation import validate_adjacency_matrix, validate_node_names
from core.matrix_operations import compute_degree_and_laplacian, frobenius_norm

DISCLAIMER = (
    "Educational Disclaimer: This laboratory is a synthetic-data educational simulator. "
    "An increase in node degree indicates a structural anomaly in the communication "
    "graph, not definitive proof of a cyberattack."
)


def get_preset_scenarios() -> dict:
    """Return synthetic baseline and anomalous network adjacency matrices.

    Returns:
        A dictionary with keys ``'nodes'`` (list of node names), ``'baseline'``
        (normal adjacency matrix), ``'anomalous_port_scan'`` (anomalous matrix),
        and ``'anomalous_db_exfil'`` (a second anomalous matrix where DB-Server
        suddenly connects to Workstation-2 and Gateway).
    """
    nodes = ["Workstation-1", "Workstation-2", "App-Server", "DB-Server", "Gateway"]
    baseline = np.array(
        [
            [0, 0, 1, 0, 1],
            [0, 0, 1, 0, 1],
            [1, 1, 0, 1, 0],
            [0, 0, 1, 0, 0],
            [1, 1, 0, 0, 0],
        ],
        dtype=np.int64,
    )
    # Scenario 1: Workstation-1 suddenly connects to Workstation-2 and DB-Server
    port_scan = baseline.copy()
    port_scan[0, 1] = port_scan[1, 0] = 1
    port_scan[0, 3] = port_scan[3, 0] = 1

    # Scenario 2: DB-Server suddenly connects to Workstation-2 and Gateway
    db_exfil = baseline.copy()
    db_exfil[3, 1] = db_exfil[1, 3] = 1
    db_exfil[3, 4] = db_exfil[4, 3] = 1

    return {
        "nodes": nodes,
        "baseline": baseline,
        "anomalous_port_scan": port_scan,
        "anomalous_db_exfil": db_exfil,
    }


def _edge_set(A: np.ndarray) -> set[tuple[int, int]]:
    """Return undirected edges of an adjacency matrix as ``(i, j)`` pairs with ``i < j``.

    Args:
        A: Validated adjacency matrix.

    Returns:
        A set of node-index pairs.
    """
    n = A.shape[0]
    return {(i, j) for i in range(n) for j in range(i + 1, n) if A[i, j] == 1}


def _connected_components(A: np.ndarray) -> int:
    """Count connected components of an undirected graph by breadth-first search.

    Args:
        A: Validated symmetric adjacency matrix.

    Returns:
        Number of connected components.
    """
    n = A.shape[0]
    visited = np.zeros(n, dtype=bool)
    components = 0
    for start in range(n):
        if visited[start]:
            continue
        components += 1
        stack = [start]
        visited[start] = True
        while stack:
            node = stack.pop()
            for neighbor in np.flatnonzero(A[node]):
                if not visited[neighbor]:
                    visited[neighbor] = True
                    stack.append(int(neighbor))
    return components


def analyze_network_anomaly(
    A_baseline: np.ndarray,
    A_current: np.ndarray,
    node_names: list[str] | None = None,
    degree_delta_threshold: int = 2,
) -> dict:
    """Compare baseline and current network topologies to flag structural anomalies.

    Computes degree vectors, Laplacian matrices (``L = D - A``), adjacency difference
    (``delta_A = A_current - A_baseline``), Frobenius norm ``||delta_A||_F``,
    degree Z-scores, Laplacian spectral summaries, graph density, connected
    components, Jaccard edge similarity, and per-edge added/removed changes.

    Args:
        A_baseline: Symmetric binary adjacency matrix for the baseline network.
        A_current: Symmetric binary adjacency matrix for the current network.
        node_names: Optional list of node labels matching the matrix dimension.
        degree_delta_threshold: Minimum absolute degree change required to flag a node.

    Returns:
        A dictionary containing adjacency/Laplacian matrices, degree vectors,
        ``delta_A``, ``frobenius_norm_delta_A``, ``z_scores``, ``flagged_nodes``,
        ``has_anomaly``, spectral and structural metrics, ``edge_changes``, and
        ``disclaimer``.

    Raises:
        ValueError: If either adjacency matrix is invalid, their shapes do not
            match, node labels are invalid, or ``degree_delta_threshold`` is not a
            positive integer.
    """
    A0 = validate_adjacency_matrix(A_baseline)
    A1 = validate_adjacency_matrix(A_current)
    if A0.shape != A1.shape:
        raise ValueError(
            f"Adjacency matrix dimension mismatch: baseline is {A0.shape} and current is {A1.shape}."
        )
    if (
        isinstance(degree_delta_threshold, bool)
        or not isinstance(degree_delta_threshold, (int, np.integer))
        or int(degree_delta_threshold) < 1
    ):
        raise ValueError("degree_delta_threshold must be a positive integer.")

    n = A0.shape[0]
    labels = validate_node_names(node_names, n)
    threshold = int(degree_delta_threshold)

    d0, D0, L0 = compute_degree_and_laplacian(A0)
    d1, D1, L1 = compute_degree_and_laplacian(A1)

    delta_A = A1 - A0
    delta_d = d1 - d0
    frob_change = frobenius_norm(delta_A)

    mean_d1 = float(np.mean(d1))
    std_d1 = float(np.std(d1))
    z_scores = [(float(d - mean_d1) / std_d1) if std_d1 > 0 else 0.0 for d in d1]
    degree_centrality_baseline = d0 / (n - 1)
    degree_centrality_current = d1 / (n - 1)

    flagged_nodes = []
    for i in range(n):
        if abs(int(delta_d[i])) >= threshold:
            flagged_nodes.append(
                {
                    "node": labels[i],
                    "baseline_degree": int(d0[i]),
                    "current_degree": int(d1[i]),
                    "delta_degree": int(delta_d[i]),
                    "z_score": round(z_scores[i], 3),
                    "reason": "degree_increase" if delta_d[i] > 0 else "degree_decrease",
                }
            )

    edge_changes = []
    for i in range(n):
        for j in range(i + 1, n):
            change = int(delta_A[i, j])
            if change != 0:
                edge_changes.append(
                    {
                        "source": labels[i],
                        "target": labels[j],
                        "change": change,
                        "type": "added" if change > 0 else "removed",
                    }
                )
    added_edges = sum(1 for item in edge_changes if item["type"] == "added")
    removed_edges = sum(1 for item in edge_changes if item["type"] == "removed")

    possible_edges = n * (n - 1) / 2
    edges_baseline = len(_edge_set(A0))
    edges_current = len(_edge_set(A1))
    density_baseline = edges_baseline / possible_edges
    density_current = edges_current / possible_edges
    union_edges = _edge_set(A0) | _edge_set(A1)
    if union_edges:
        jaccard_similarity = len(_edge_set(A0) & _edge_set(A1)) / len(union_edges)
    else:
        jaccard_similarity = 1.0

    eigenvalues_baseline = np.linalg.eigvalsh(L0.astype(float))
    eigenvalues_current = np.linalg.eigvalsh(L1.astype(float))
    eigenvalues_baseline = np.maximum(eigenvalues_baseline, 0.0)
    eigenvalues_current = np.maximum(eigenvalues_current, 0.0)
    algebraic_connectivity_baseline = float(eigenvalues_baseline[1]) if n > 1 else 0.0
    algebraic_connectivity_current = float(eigenvalues_current[1]) if n > 1 else 0.0
    laplacian_spectral_shift = float(
        np.max(np.abs(eigenvalues_current - eigenvalues_baseline))
    )

    return {
        "nodes": labels,
        "A_baseline": A0,
        "A_current": A1,
        "degree_baseline": d0,
        "degree_current": d1,
        "degree_centrality_baseline": np.round(degree_centrality_baseline, 4),
        "degree_centrality_current": np.round(degree_centrality_current, 4),
        "D_current": D1,
        "L_baseline": L0,
        "L_current": L1,
        "delta_A": delta_A,
        "delta_degree": delta_d,
        "frobenius_norm_delta_A": round(frob_change, 4),
        "z_scores": [round(z, 3) for z in z_scores],
        "flagged_nodes": flagged_nodes,
        "has_anomaly": len(flagged_nodes) > 0,
        "max_abs_degree_delta": int(np.max(np.abs(delta_d))) if n else 0,
        "edge_changes": edge_changes,
        "changed_edges": len(edge_changes),
        "added_edges": added_edges,
        "removed_edges": removed_edges,
        "density_baseline": round(float(density_baseline), 4),
        "density_current": round(float(density_current), 4),
        "average_degree_baseline": round(float(np.mean(d0)), 4),
        "average_degree_current": round(float(np.mean(d1)), 4),
        "jaccard_similarity": round(float(jaccard_similarity), 4),
        "laplacian_eigenvalues_baseline": np.round(eigenvalues_baseline, 4).tolist(),
        "laplacian_eigenvalues_current": np.round(eigenvalues_current, 4).tolist(),
        "algebraic_connectivity_baseline": round(algebraic_connectivity_baseline, 4),
        "algebraic_connectivity_current": round(algebraic_connectivity_current, 4),
        "laplacian_spectral_shift": round(laplacian_spectral_shift, 4),
        "connected_components_baseline": _connected_components(A0),
        "connected_components_current": _connected_components(A1),
        "disclaimer": DISCLAIMER,
    }
