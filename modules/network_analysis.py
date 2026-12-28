"""Laboratory 3: Matrix-Based Network Structure & Anomaly Analysis."""

import numpy as np
from core.validation import validate_adjacency_matrix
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
        (normal adjacency matrix), and ``'anomalous_port_scan'`` (anomalous matrix).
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
    # Scenario: Workstation-1 suddenly connects to Workstation-2 and DB-Server
    port_scan = baseline.copy()
    port_scan[0, 1] = port_scan[1, 0] = 1
    port_scan[0, 3] = port_scan[3, 0] = 1

    return {
        "nodes": nodes,
        "baseline": baseline,
        "anomalous_port_scan": port_scan,
    }


def analyze_network_anomaly(
    A_baseline: np.ndarray,
    A_current: np.ndarray,
    node_names: list[str] | None = None,
    degree_delta_threshold: int = 2,
) -> dict:
    """Compare baseline and current network topologies to flag structural anomalies.

    Computes degree vectors, Laplacian matrices (``L = D - A``), adjacency difference
    (``delta_A = A_current - A_baseline``), Frobenius norm ``||delta_A||_F``, and
    degree Z-scores.

    Args:
        A_baseline: Symmetric binary adjacency matrix for the baseline network.
        A_current: Symmetric binary adjacency matrix for the current network.
        node_names: Optional list of node labels matching the matrix dimension.
        degree_delta_threshold: Minimum absolute degree change required to flag a node.

    Returns:
        A dictionary containing adjacency/Laplacian matrices, degree vectors,
        ``delta_A``, ``frobenius_norm_delta_A``, ``z_scores``, ``flagged_nodes``,
        ``has_anomaly``, and ``disclaimer``.

    Raises:
        ValueError: If either adjacency matrix is invalid or their shapes do not match.
    """
    A0 = validate_adjacency_matrix(A_baseline)
    A1 = validate_adjacency_matrix(A_current)
    if A0.shape != A1.shape:
        raise ValueError(
            f"Adjacency matrix dimension mismatch: baseline is {A0.shape} and current is {A1.shape}."
        )

    n = A0.shape[0]
    labels = node_names if node_names and len(node_names) == n else [f"Node-{i + 1}" for i in range(n)]

    d0, D0, L0 = compute_degree_and_laplacian(A0)
    d1, D1, L1 = compute_degree_and_laplacian(A1)

    delta_A = A1 - A0
    delta_d = d1 - d0
    frob_change = frobenius_norm(delta_A)

    mean_d1 = float(np.mean(d1))
    std_d1 = float(np.std(d1))
    z_scores = [(float(d - mean_d1) / std_d1) if std_d1 > 0 else 0.0 for d in d1]

    flagged_nodes = []
    for i in range(n):
        if abs(int(delta_d[i])) >= degree_delta_threshold:
            flagged_nodes.append(
                {
                    "node": labels[i],
                    "baseline_degree": int(d0[i]),
                    "current_degree": int(d1[i]),
                    "delta_degree": int(delta_d[i]),
                    "z_score": round(z_scores[i], 3),
                }
            )

    return {
        "nodes": labels,
        "A_baseline": A0,
        "A_current": A1,
        "degree_baseline": d0,
        "degree_current": d1,
        "D_current": D1,
        "L_baseline": L0,
        "L_current": L1,
        "delta_A": delta_A,
        "delta_degree": delta_d,
        "frobenius_norm_delta_A": round(frob_change, 4),
        "z_scores": [round(z, 3) for z in z_scores],
        "flagged_nodes": flagged_nodes,
        "has_anomaly": len(flagged_nodes) > 0,
        "disclaimer": DISCLAIMER,
    }
