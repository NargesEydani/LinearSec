import numpy as np
import pytest
from modules.network_analysis import get_preset_scenarios, analyze_network_anomaly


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


def test_invalid_asymmetric_adjacency():
    bad_A = np.array([[0, 1], [0, 0]], dtype=np.int64)
    with pytest.raises(ValueError):
        analyze_network_anomaly(bad_A, bad_A)
