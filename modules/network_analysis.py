"""Laboratory 3: Matrix-Based Network Structure & Anomaly Analysis."""

import numpy as np
from core.validation import validate_adjacency_matrix
from core.matrix_operations import compute_degree_and_laplacian, frobenius_norm

DISCLAIMER = (
    "توضیح علمی: این آزمایشگاه یک شبیه‌ساز آموزشی بر پایه داده‌های مصنوعی است. "
    "افزایش درجه یک گره صرفاً نشان‌دهنده ناهنجاری ساختاری در گراف ارتباطات است و "
    "به‌تنهایی اثبات قطعی وقوع حمله سایبری محسوب نمی‌شود."
)


def get_preset_scenarios() -> dict:
    """Return synthetic baseline and anomalous network scenarios."""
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
    # Scenario: Workstation-1 suddenly connects to Workstation-2 and DB-Server (lateral movement / scan)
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
    """
    Compare baseline and current adjacency matrices using degree vectors,
    Laplacian matrices, Frobenius norm of delta A, and degree z-scores.
    """
    A0 = validate_adjacency_matrix(A_baseline)
    A1 = validate_adjacency_matrix(A_current)
    if A0.shape != A1.shape:
        raise ValueError("ابعاد ماتریس مجاورت پایه و ماتریس فعلی باید یکسان باشد.")

    n = A0.shape[0]
    labels = node_names if node_names and len(node_names) == n else [f"Node-{i+1}" for i in range(n)]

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
