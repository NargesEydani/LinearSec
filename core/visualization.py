"""Interactive Plotly visualization utilities for LinearSec."""

import numpy as np
import plotly.graph_objects as go


def matrix_to_latex(matrix: np.ndarray, name: str | None = None) -> str:
    """Convert a 1D or 2D integer NumPy array into a LaTeX bmatrix string.

    Args:
        matrix: A 1D or 2D NumPy array.
        name: Optional left-hand side label (e.g., ``"K^{-1}"``).

    Returns:
        A LaTeX-formatted string suitable for ``st.latex``.
    """
    arr = np.asarray(matrix)
    if arr.ndim == 1:
        rows = " & ".join(str(int(v)) for v in arr)
        body = rows
    else:
        rows = [" & ".join(str(int(v)) for v in row) for row in arr]
        body = r" \\ ".join(rows)

    latex_mat = rf"\begin{{bmatrix}} {body} \end{{bmatrix}}"
    return f"{name} = {latex_mat}" if name else latex_mat


def plot_matrix_heatmap(
    matrix: np.ndarray,
    title: str,
    row_labels: list[str] | None = None,
    col_labels: list[str] | None = None,
    colorscale: str = "Blues",
) -> go.Figure:
    """Create an annotated Plotly heatmap for a 2D matrix.

    Args:
        matrix: A 2D numerical NumPy array.
        title: Chart title.
        row_labels: Optional labels for matrix rows.
        col_labels: Optional labels for matrix columns.
        colorscale: Plotly colorscale name (defaults to ``"Blues"``).

    Returns:
        A configured ``plotly.graph_objects.Figure`` instance.
    """
    arr = np.asarray(matrix)
    n_rows, n_cols = arr.shape
    y_labels = row_labels if row_labels else [f"R{i + 1}" for i in range(n_rows)]
    x_labels = col_labels if col_labels else [f"C{j + 1}" for j in range(n_cols)]

    fig = go.Figure(
        data=go.Heatmap(
            z=arr,
            x=x_labels,
            y=y_labels,
            text=arr.astype(str),
            texttemplate="%{text}",
            colorscale=colorscale,
            showscale=False,
            hovertemplate="Row: %{y}<br>Col: %{x}<br>Value: %{z}<extra></extra>",
        )
    )
    fig.update_layout(
        title=title,
        yaxis=dict(autorange="reversed"),
        margin=dict(l=30, r=30, t=45, b=30),
        height=320,
    )
    return fig


def plot_network_graph(
    A: np.ndarray,
    node_names: list[str],
    flagged_nodes: set[str] | None = None,
    delta_A: np.ndarray | None = None,
    title: str = "Network Topology",
) -> go.Figure:
    """Render an interactive undirected network graph using a circular layout.

    Highlights newly added edges (where ``delta_A > 0``) in crimson and flags
    anomalous nodes in red.

    Args:
        A: Symmetric binary adjacency matrix of shape ``(n, n)``.
        node_names: List of node labels of length ``n``.
        flagged_nodes: Optional set of node names flagged as anomalous.
        delta_A: Optional difference matrix ``A_current - A_baseline`` to highlight
            newly added edges.
        title: Chart title.

    Returns:
        A configured ``plotly.graph_objects.Figure`` instance.
    """
    n = A.shape[0]
    flagged = flagged_nodes or set()
    angles = np.linspace(0, 2 * np.pi, n, endpoint=False)
    x_coords = np.cos(angles)
    y_coords = np.sin(angles)

    normal_edge_x, normal_edge_y = [], []
    new_edge_x, new_edge_y = [], []

    for i in range(n):
        for j in range(i + 1, n):
            if A[i, j] == 1:
                is_new = delta_A is not None and delta_A[i, j] > 0
                target_x = new_edge_x if is_new else normal_edge_x
                target_y = new_edge_y if is_new else normal_edge_y
                target_x.extend([x_coords[i], x_coords[j], None])
                target_y.extend([y_coords[i], y_coords[j], None])

    traces = [
        go.Scatter(
            x=normal_edge_x,
            y=normal_edge_y,
            mode="lines",
            line=dict(width=2, color="#64748B"),
            hoverinfo="none",
            name="Baseline Edge",
        )
    ]

    if new_edge_x:
        traces.append(
            go.Scatter(
                x=new_edge_x,
                y=new_edge_y,
                mode="lines",
                line=dict(width=3, color="#EF4444", dash="dash"),
                hoverinfo="none",
                name="New Edge (ΔA > 0)",
            )
        )

    degrees = np.sum(A, axis=1)
    node_colors = ["#EF4444" if name in flagged else "#2563EB" for name in node_names]
    hover_texts = [
        f"<b>{name}</b><br>Degree: {int(deg)}<br>Status: {'Flagged' if name in flagged else 'Normal'}"
        for name, deg in zip(node_names, degrees)
    ]

    traces.append(
        go.Scatter(
            x=x_coords,
            y=y_coords,
            mode="markers+text",
            text=node_names,
            textposition="top center",
            hovertext=hover_texts,
            hoverinfo="text",
            marker=dict(size=22, color=node_colors, line=dict(width=2, color="#FFFFFF")),
            name="Devices",
        )
    )

    fig = go.Figure(data=traces)
    fig.update_layout(
        title=title,
        showlegend=True,
        legend=dict(orientation="h", yanchor="bottom", y=-0.15, xanchor="center", x=0.5),
        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False, range=[-1.45, 1.45]),
        yaxis=dict(showgrid=False, zeroline=False, showticklabels=False, range=[-1.45, 1.45]),
        margin=dict(l=20, r=20, t=45, b=40),
        height=380,
    )
    return fig


def plot_degree_comparison(
    node_names: list[str],
    d_baseline: np.ndarray,
    d_current: np.ndarray,
) -> go.Figure:
    """Create a grouped bar chart comparing baseline and current node degrees.

    Args:
        node_names: List of node labels.
        d_baseline: 1D array of baseline node degrees.
        d_current: 1D array of current node degrees.

    Returns:
        A configured ``plotly.graph_objects.Figure`` instance.
    """
    fig = go.Figure(
        data=[
            go.Bar(name="Baseline Degree", x=node_names, y=d_baseline, marker_color="#3B82F6"),
            go.Bar(name="Current Degree", x=node_names, y=d_current, marker_color="#F59E0B"),
        ]
    )
    fig.update_layout(
        title="Node Degree Comparison (Baseline vs. Current)",
        barmode="group",
        yaxis_title="Degree",
        xaxis_title="Device",
        margin=dict(l=30, r=30, t=45, b=30),
        height=340,
    )
    return fig
