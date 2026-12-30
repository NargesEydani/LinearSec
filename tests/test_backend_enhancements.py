"""Tests for strengthened backend algorithms, validation, and metrics."""

import numpy as np
import pytest

from core.matrix_operations import (
    exact_int_adjugate,
    exact_int_determinant,
    gf2_rank,
    mod_matrix_inverse,
)
from core.validation import validate_adjacency_matrix, validate_node_names
from modules.encryption import (
    analyze_hill_key,
    hill_encrypt,
    recover_hill_key,
)
from modules.error_detection import (
    HAMMING_7_4_G,
    HAMMING_7_4_H,
    build_syndrome_table,
    compute_minimum_distance,
    run_linear_block_code,
    supports_single_bit_correction,
)
from modules.network_analysis import analyze_network_anomaly, get_preset_scenarios

KEY_2X2 = np.array([[3, 3], [2, 5]], dtype=np.int64)
KEY_3X3 = np.array([[6, 24, 1], [13, 16, 10], [20, 17, 15]], dtype=np.int64)


def test_exact_determinant_and_adjugate_support_larger_matrices():
    matrix = np.array(
        [
            [2, 0, 1, 3],
            [1, 1, 0, 2],
            [0, 2, 1, 0],
            [3, 0, 2, 1],
        ],
        dtype=np.int64,
    )
    det = exact_int_determinant(matrix)
    assert det == round(np.linalg.det(matrix))
    adj = exact_int_adjugate(matrix)
    assert np.array_equal(matrix @ adj, det * np.eye(4, dtype=np.int64))

    singular = np.array([[1, 2, 3], [2, 4, 6], [1, 0, 1]], dtype=np.int64)
    assert exact_int_determinant(singular) == 0


def test_modular_inverse_works_for_4x4_identity_and_rejects_bad_modulus():
    identity = np.eye(4, dtype=np.int64)
    inv, det_mod, det_inv = mod_matrix_inverse(identity, mod=26)
    assert np.array_equal(inv, identity)
    assert det_mod == 1
    assert det_inv == 1

    with pytest.raises(ValueError):
        mod_matrix_inverse(identity, mod=1)


def test_gf2_rank_matches_expected_values():
    assert gf2_rank(HAMMING_7_4_H) == 3
    assert gf2_rank(HAMMING_7_4_G) == 4
    assert gf2_rank(np.array([[1, 1], [1, 1]], dtype=np.int64)) == 1
    with pytest.raises(ValueError):
        gf2_rank(np.array([1, 0, 1], dtype=np.int64))


def test_known_plaintext_attack_recovers_2x2_key():
    plaintext = "HILL"
    ciphertext = hill_encrypt(plaintext, KEY_2X2)["output_text"]
    recovered = recover_hill_key(plaintext, ciphertext, key_size=2)
    assert np.array_equal(recovered["key"], KEY_2X2)
    assert recovered["verified_blocks"] == 2
    assert recovered["key_report"].is_valid


def test_known_plaintext_attack_recovers_3x3_key_from_multiple_blocks():
    plaintext = "ACTHELLOWORLDXY"
    ciphertext = hill_encrypt(plaintext, KEY_3X3)["output_text"]
    recovered = recover_hill_key(plaintext, ciphertext, key_size=3)
    assert np.array_equal(recovered["key"], KEY_3X3)
    assert recovered["verified_blocks"] == 5


def test_known_plaintext_attack_rejects_insufficient_or_degenerate_data():
    with pytest.raises(ValueError):
        recover_hill_key("HI", "TC", key_size=2)
    with pytest.raises(ValueError):
        recover_hill_key("AAAA", "AAAA", key_size=2)
    with pytest.raises(ValueError):
        recover_hill_key("HILL", "TCOZ", key_size=4)
    with pytest.raises(ValueError):
        recover_hill_key("HILL", "TC", key_size=2)


def test_invalid_pad_character_is_rejected():
    for bad in ("x", "XY", "", 7):
        with pytest.raises(ValueError):
            hill_encrypt("HI", KEY_2X2, pad_char=bad)


def test_hamming_minimum_distance_and_syndrome_table():
    assert compute_minimum_distance(HAMMING_7_4_G) == 3
    table = build_syndrome_table(HAMMING_7_4_H)
    assert table["unique_nonzero_columns"] is True
    for position in range(1, 8):
        column = tuple(int(v) for v in HAMMING_7_4_H[:, position - 1])
        assert table["syndrome_to_bit"][column] == position

    duplicate_h = np.array([[1, 1, 0], [0, 0, 1]], dtype=np.int64)
    assert supports_single_bit_correction(duplicate_h) is False
    assert build_syndrome_table(duplicate_h)["syndrome_to_bit"][(1, 0)] == 1


def test_correction_statuses_cover_all_channel_outcomes():
    clean = run_linear_block_code("1011")
    assert clean["correction_status"] == "no_error"
    assert clean["error_weight"] == 0
    assert clean["minimum_distance"] == 3

    single = run_linear_block_code("1011", error_positions=[2])
    assert single["correction_status"] == "corrected"
    assert single["error_weight"] == 1
    assert single["corrected_codeword_valid"] is True

    double = run_linear_block_code("1011", error_positions=[2, 5])
    assert double["correction_status"] == "miscorrected"
    assert double["error_weight"] == 2
    assert double["uncorrectable"] is False

    hidden = run_linear_block_code("1011", error_positions=[1, 2, 3])
    assert hidden["correction_status"] == "undetected_error"
    assert hidden["undetected_error"] is True

    cancelled = run_linear_block_code("1011", error_positions=[2, 2])
    assert cancelled["correction_status"] == "no_error"
    assert cancelled["error_weight"] == 0


def test_uncorrectable_status_when_columns_not_unique():
    G = np.array([[1, 1]], dtype=np.int64)
    H = np.array([[1, 1]], dtype=np.int64)
    res = run_linear_block_code("1", error_positions=[1], G=G, H=H)
    assert res["error_detected"] is True
    assert res["supports_single_bit_correction"] is False
    assert res["located_bit_position"] is None
    assert res["correction_status"] == "uncorrectable"


def test_adjacency_validation_rejects_non_integer_and_non_finite_values():
    with pytest.raises(ValueError):
        validate_adjacency_matrix(np.array([[0, 0.5], [0.5, 0]], dtype=float))
    with pytest.raises(ValueError):
        validate_adjacency_matrix(np.array([[0, np.nan], [np.nan, 0]], dtype=float))
    valid_float = validate_adjacency_matrix(np.array([[0, 1.0], [1.0, 0]], dtype=float))
    assert valid_float.dtype == np.int64
    with pytest.raises(ValueError):
        validate_adjacency_matrix(np.array([["0", "1"], ["1", "0"]]))


def test_node_name_validation():
    assert validate_node_names(None, 3) == ["Node-1", "Node-2", "Node-3"]
    with pytest.raises(ValueError):
        validate_node_names(["A", "B"], 3)
    with pytest.raises(ValueError):
        validate_node_names(["A", "A"], 2)
    with pytest.raises(ValueError):
        validate_node_names(["A", " "], 2)


def test_network_extended_metrics_and_second_anomaly_scenario():
    data = get_preset_scenarios()
    assert "anomalous_db_exfil" in data
    res = analyze_network_anomaly(
        data["baseline"],
        data["anomalous_db_exfil"],
        data["nodes"],
        degree_delta_threshold=2,
    )
    flagged = {item["node"]: item for item in res["flagged_nodes"]}
    assert "DB-Server" in flagged
    assert flagged["DB-Server"]["delta_degree"] == 2
    assert flagged["DB-Server"]["reason"] == "degree_increase"
    assert res["changed_edges"] == 2
    assert res["added_edges"] == 2
    assert res["removed_edges"] == 0
    assert len(res["edge_changes"]) == 2
    assert res["jaccard_similarity"] < 1.0
    assert res["max_abs_degree_delta"] == 2
    assert len(res["laplacian_eigenvalues_current"]) == len(data["nodes"])
    assert res["algebraic_connectivity_current"] > 0.0
    assert res["connected_components_current"] == 1
    assert res["density_current"] > res["density_baseline"]
    assert res["frobenius_norm_delta_A"] == 2.0


def test_network_validation_rejects_bad_threshold_and_labels():
    data = get_preset_scenarios()
    with pytest.raises(ValueError):
        analyze_network_anomaly(data["baseline"], data["baseline"], degree_delta_threshold=0)
    with pytest.raises(ValueError):
        analyze_network_anomaly(data["baseline"], data["baseline"], degree_delta_threshold=True)
    with pytest.raises(ValueError):
        analyze_network_anomaly(data["baseline"], data["baseline"], node_names=["A"])
