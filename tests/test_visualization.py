import numpy as np
import plotly.graph_objects as go
import pytest

from core.visualization import (
    matrix_to_latex,
    plot_degree_comparison,
    plot_matrix_heatmap,
    plot_network_graph,
    plot_syndrome_comparison,
    vector_to_latex,
)
from modules.error_detection import HAMMING_7_4_H, run_linear_block_code
from modules.network_analysis import get_preset_scenarios


def test_vector_to_latex_column_and_row():
    column = vector_to_latex(np.array([1, 2, 3]), name="v")
    assert r"\begin{bmatrix} 1 \\ 2 \\ 3 \end{bmatrix}" in column
    assert column.startswith("v = ")

    row = vector_to_latex(np.array([1, 2, 3]), column=False)
    assert r"\begin{bmatrix} 1 & 2 & 3 \end{bmatrix}" in row


def test_matrix_to_latex_1d_and_2d():
    assert r"\begin{bmatrix} 4 & 5 \end{bmatrix}" in matrix_to_latex(np.array([4, 5]))
    latex = matrix_to_latex(np.array([[3, 3], [2, 5]]), name=r"K \bmod 26")
    assert r"K \bmod 26 = " in latex
    assert r"3 & 3 \\ 2 & 5" in latex


def test_plot_syndrome_comparison_highlights_matching_column():
    res = run_linear_block_code("1011", error_positions=[2])
    fig = plot_syndrome_comparison(
        HAMMING_7_4_H,
        res["syndrome"],
        located_bit=res["located_bit_position"],
        dark_mode=True,
    )
    assert isinstance(fig, go.Figure)
    heatmap = fig.data[0]
    assert isinstance(heatmap, go.Heatmap)
    assert list(heatmap.x) == ["C1", "C2", "C3", "C4", "C5", "C6", "C7", "s"]
    assert len(fig.layout.shapes) == 2  # syndrome outline + matched column outline
    assert fig.layout.annotations[0].text == "تطابق"


def test_plot_syndrome_comparison_rejects_mismatched_shape():
    with pytest.raises(ValueError):
        plot_syndrome_comparison(HAMMING_7_4_H, np.array([1, 0]))


def test_plot_matrix_heatmap_handles_zmid_and_dark_mode():
    delta = np.array([[0, 1], [-1, 0]])
    fig = plot_matrix_heatmap(
        delta, "Delta", colorscale="RdBu", zmid=0, dark_mode=True
    )
    assert isinstance(fig, go.Figure)
    assert fig.data[0].zmid == 0


def test_plot_network_graph_highlights_added_and_removed_edges():
    scenarios = get_preset_scenarios()
    baseline = scenarios["baseline"]
    current = baseline.copy()
    # Add one edge and remove one edge relative to baseline.
    current[0, 1] = current[1, 0] = 1
    assert current[0, 4] == 1
    current[0, 4] = current[4, 0] = 0
    delta = current - baseline

    fig = plot_network_graph(
        current,
        scenarios["nodes"],
        flagged_nodes={"Workstation-1"},
        delta_A=delta,
        dark_mode=True,
    )
    assert isinstance(fig, go.Figure)
    names = {trace.name for trace in fig.data if trace.name}
    assert "یال افزوده‌شده" in names
    assert "یال حذف‌شده" in names


def test_plot_degree_comparison_marks_flagged_nodes():
    fig = plot_degree_comparison(
        ["A", "B", "C"],
        np.array([1, 2, 3]),
        np.array([3, 2, 1]),
        flagged_nodes={"A"},
        dark_mode=False,
    )
    assert isinstance(fig, go.Figure)
    assert len(fig.data) == 2
    current_trace = fig.data[1]
    assert len(current_trace.marker.color) == 3
