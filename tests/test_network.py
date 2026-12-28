import numpy as np
import pytest

from modules.network_analysis import analyze_network_anomaly, get_preset_scenarios


def test_laplacian_properties_and_no_anomaly():
    data = get_preset_scenarios()
    res = analyze_network_anomaly(data["baseline"], data["baseline"], data["nodes"])
    L = res["L_current"]

    assert np.array_equal(L, L.T)  # Symmetric
    assert np.all(np.sum(L, axis=1) == 0)  # Row sums equal zero
    assert res["frobenius_norm_delta_A"] == 0.0
    assert res["has_anomaly"] is False


def test_port_scan_anomaly_detection():
    data = get_preset_scenarios()
    res = analyze_network_anomaly(
        data["baseline"], data["anomalous_port_scan"], data["nodes"], degree_delta_threshold=2
    )
    assert res["has_anomaly"] is True
    flagged_names = [item["node"] for item in res["flagged_nodes"]]
    assert "Workstation-1" in flagged_names
    assert res["frobenius_norm_delta_A"] == 2.0


def test_threshold_above_degree_change_suppresses_flags():
    data = get_preset_scenarios()
    res = analyze_network_anomaly(
        data["baseline"], data["anomalous_port_scan"], data["nodes"], degree_delta_threshold=3
    )
    assert res["has_anomaly"] is False
    assert res["flagged_nodes"] == []
    assert res["frobenius_norm_delta_A"] == 2.0


def test_removed_edge_detected_with_negative_delta():
    data = get_preset_scenarios()
    baseline = data["baseline"]
    current = baseline.copy()
    # Remove the App-Server (2) <-> DB-Server (3) edge from the baseline graph.
    assert current[2, 3] == 1
    current[2, 3] = current[3, 2] = 0

    res = analyze_network_anomaly(
        baseline, current, data["nodes"], degree_delta_threshold=1
    )
    assert res["delta_A"][2, 3] == -1
    assert res["delta_A"][3, 2] == -1
    assert np.isclose(res["frobenius_norm_delta_A"], np.sqrt(2))
    flagged_names = {item["node"] for item in res["flagged_nodes"]}
    assert {"App-Server", "DB-Server"} <= flagged_names


def test_manual_adjacency_edit_preserves_symmetry_requirement():
    data = get_preset_scenarios()
    current = data["baseline"].copy()
    # A one-sided edge edit creates an asymmetric (invalid) adjacency matrix.
    current[0, 3] = 1
    with pytest.raises(ValueError):
        analyze_network_anomaly(data["baseline"], current)


def test_invalid_asymmetric_adjacency():
    bad_A = np.array([[0, 1], [0, 0]], dtype=np.int64)
    with pytest.raises(ValueError):
        analyze_network_anomaly(bad_A, bad_A)


def test_invalid_self_loop_and_non_binary_adjacency():
    with pytest.raises(ValueError):
        analyze_network_anomaly(np.array([[1, 0], [0, 0]]), np.array([[0, 0], [0, 0]]))
    with pytest.raises(ValueError):
        analyze_network_anomaly(np.array([[0, 2], [2, 0]]), np.array([[0, 0], [0, 0]]))
