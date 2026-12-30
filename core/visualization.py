"""Interactive Plotly visualization utilities for LinearSec."""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go

_FONT_FAMILY = "Vazirmatn, Inter, Segoe UI, Tahoma, sans-serif"


def _palette(dark_mode: bool) -> dict[str, str]:
    """Return a theme-aware color palette for Plotly figures.

    Args:
        dark_mode: Whether the host application is using a dark theme.

    Returns:
        A dictionary mapping semantic color names to CSS color strings.
    """
    if dark_mode:
        return {
            "text": "#E8F0FC",
            "muted": "#91A3BB",
            "grid": "rgba(135, 165, 205, 0.14)",
            "axis": "rgba(135, 165, 205, 0.30)",
            "hover_bg": "#111B2B",
            "primary": "#1687E8",
            "primary_strong": "#1687E8",
            "cyan": "#20D6D2",
            "danger": "#FF5C72",
            "danger_strong": "#FF5C72",
            "warning": "#F5B942",
            "baseline_edge": "#52698A",
            "seq_low": "#0D1727",
            "seq_high": "#1687E8",
            "red_low": "#0D1727",
            "red_high": "#C74358",
            "zero_cell": "#0D1727",
            "one_cell": "#0F6FC4",
            "heat_text": "#E8F0FC",
            "node_outline": "#080D19",
            "legend_bg": "rgba(11, 18, 32, 0.75)",
        }
    return {
        "text": "#0F172A",
        "muted": "#475569",
        "grid": "rgba(100, 116, 139, 0.18)",
        "axis": "rgba(100, 116, 139, 0.35)",
        "hover_bg": "#FFFFFF",
        "primary": "#1687E8",
        "primary_strong": "#0F6FC4",
        "cyan": "#0891B2",
        "danger": "#DC2626",
        "danger_strong": "#EF4444",
        "warning": "#D97706",
        "baseline_edge": "#64748B",
        "seq_low": "#F8FAFC",
        "seq_high": "#93C5FD",
        "red_low": "#F8FAFC",
        "red_high": "#FCA5A5",
        "zero_cell": "#E2E8F0",
        "one_cell": "#93C5FD",
        "heat_text": "#0F172A",
        "node_outline": "#FFFFFF",
        "legend_bg": "rgba(255, 255, 255, 0.75)",
    }


def _matrix_colorscale(colorscale: str, dark_mode: bool) -> str | list:
    """Resolve a theme-friendly colorscale for matrix heatmaps.

    Args:
        colorscale: Requested Plotly colorscale name (``"Blues"``, ``"Reds"``,
            or ``"RdBu"``).
        dark_mode: Whether the host application is using a dark theme.

    Returns:
        Either a custom Plotly colorscale definition or the original name.
    """
    pal = _palette(dark_mode)
    if colorscale == "Blues":
        return [[0.0, pal["seq_low"]], [1.0, pal["seq_high"]]]
    if colorscale == "Reds":
        return [[0.0, pal["red_low"]], [1.0, pal["red_high"]]]
    if colorscale == "RdBu":
        if dark_mode:
            return [[0.0, "#C74358"], [0.5, "#111B2B"], [1.0, "#0F6FC4"]]
        return [[0.0, "#FCA5A5"], [0.5, "#F8FAFC"], [1.0, "#93C5FD"]]
    return colorscale


def _apply_base_layout(
    fig: go.Figure,
    title: str,
    dark_mode: bool,
    height: int,
    margin: dict[str, int] | None = None,
) -> None:
    """Apply shared theme-aware layout settings to a Plotly figure.

    Args:
        fig: Figure to update in place.
        title: Chart title text.
        dark_mode: Whether the host application is using a dark theme.
        height: Figure height in pixels.
        margin: Optional margin dictionary.
    """
    pal = _palette(dark_mode)
    fig.update_layout(
        font=dict(family=_FONT_FAMILY, color=pal["text"], size=13),
        title=dict(
            text=title,
            x=0.5,
            xanchor="center",
            font=dict(size=15, color=pal["text"]),
        ),
        paper_bgcolor="rgba(0, 0, 0, 0)",
        plot_bgcolor="rgba(0, 0, 0, 0)",
        hoverlabel=dict(
            bgcolor=pal["hover_bg"],
            bordercolor=pal["axis"],
            font=dict(color=pal["text"], family=_FONT_FAMILY),
        ),
        margin=margin or dict(l=20, r=20, t=62, b=30),
        height=height,
    )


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


def vector_to_latex(
    vector: np.ndarray,
    name: str | None = None,
    column: bool = True,
) -> str:
    """Convert a 1D numeric vector into a LaTeX row or column bmatrix string.

    Args:
        vector: A 1D NumPy array or array-like object.
        name: Optional left-hand side label (e.g., ``"P"``).
        column: If ``True`` (default), render a column vector; otherwise render
            a single-row vector.

    Returns:
        A LaTeX-formatted string suitable for ``st.latex``.
    """
    arr = np.asarray(vector).reshape(-1)
    if column:
        body = r" \\ ".join(str(int(v)) for v in arr)
    else:
        body = " & ".join(str(int(v)) for v in arr)
    latex_mat = rf"\begin{{bmatrix}} {body} \end{{bmatrix}}"
    return f"{name} = {latex_mat}" if name else latex_mat


def plot_matrix_heatmap(
    matrix: np.ndarray,
    title: str,
    row_labels: list[str] | None = None,
    col_labels: list[str] | None = None,
    colorscale: str = "Blues",
    *,
    dark_mode: bool = False,
    zmid: float | None = None,
) -> go.Figure:
    """Create an annotated, theme-aware Plotly heatmap for a 2D matrix.

    Args:
        matrix: A 2D numerical NumPy array.
        title: Chart title.
        row_labels: Optional labels for matrix rows.
        col_labels: Optional labels for matrix columns.
        colorscale: Plotly colorscale name (defaults to ``"Blues"``).
        dark_mode: Whether to render with a dark theme.
        zmid: Optional midpoint used for diverging colorscales (e.g., ``0`` for
            a difference matrix ``delta_A``).

    Returns:
        A configured ``plotly.graph_objects.Figure`` instance.
    """
    arr = np.asarray(matrix)
    n_rows, n_cols = arr.shape
    y_labels = row_labels if row_labels else [f"R{i + 1}" for i in range(n_rows)]
    x_labels = col_labels if col_labels else [f"C{j + 1}" for j in range(n_cols)]
    pal = _palette(dark_mode)

    text = [
        [
            f"{v:g}" if isinstance(v, (float, np.floating)) else str(int(v))
            for v in row
        ]
        for row in arr
    ]

    heatmap_kwargs: dict = dict(
        z=arr,
        x=x_labels,
        y=y_labels,
        text=text,
        texttemplate="%{text}",
        colorscale=_matrix_colorscale(colorscale, dark_mode),
        showscale=False,
        xgap=3,
        ygap=3,
        textfont=dict(color=pal["heat_text"], size=13),
        hovertemplate="سطر: %{y}<br>ستون: %{x}<br>مقدار: %{z}<extra></extra>",
    )
    if zmid is not None:
        heatmap_kwargs["zmid"] = zmid

    fig = go.Figure(data=go.Heatmap(**heatmap_kwargs))
    _apply_base_layout(
        fig,
        title=title,
        dark_mode=dark_mode,
        height=max(300, 120 + 38 * n_rows),
        margin=dict(l=20, r=20, t=62, b=20),
    )
    fig.update_layout(
        yaxis=dict(autorange="reversed"),
    )
    fig.update_xaxes(
        showgrid=False,
        linecolor=pal["axis"],
        tickfont=dict(color=pal["muted"], size=12),
    )
    fig.update_yaxes(
        showgrid=False,
        linecolor=pal["axis"],
        tickfont=dict(color=pal["muted"], size=12),
    )
    return fig


def plot_syndrome_comparison(
    H: np.ndarray,
    syndrome: np.ndarray,
    located_bit: int | None = None,
    *,
    dark_mode: bool = False,
) -> go.Figure:
    """Visualize a syndrome alongside every column of the parity-check matrix.

    The heatmap displays the columns ``C1..Cn`` of ``H`` plus a final ``s``
    column containing the computed syndrome. When ``located_bit`` is provided,
    the matching column is outlined to show how single-bit error localization
    works.

    Args:
        H: Parity-check matrix of shape ``(n - k, n)`` over GF(2).
        syndrome: Syndrome vector of length ``n - k`` over GF(2).
        located_bit: Optional 1-based column index matched by the decoder.
        dark_mode: Whether to render with a dark theme.

    Returns:
        A configured ``plotly.graph_objects.Figure`` instance.

    Raises:
        ValueError: If ``H`` is not 2D or the syndrome length does not match
            the number of rows in ``H``.
    """
    H_arr = np.asarray(H, dtype=np.int64) % 2
    syn = np.asarray(syndrome, dtype=np.int64).reshape(-1) % 2
    if H_arr.ndim != 2:
        raise ValueError("Parity-check matrix H must be a 2D array.")
    if syn.shape[0] != H_arr.shape[0]:
        raise ValueError(
            f"Syndrome length ({syn.shape[0]}) does not match the number of rows in H ({H_arr.shape[0]})."
        )

    n_cols = H_arr.shape[1]
    n_rows = H_arr.shape[0]
    pal = _palette(dark_mode)
    z = np.column_stack([H_arr, syn])
    x_labels = [f"C{j + 1}" for j in range(n_cols)] + ["s"]
    y_labels = [f"s{i + 1}" for i in range(n_rows)]
    text = [[str(int(v)) for v in row] for row in z]

    fig = go.Figure(
        data=go.Heatmap(
            z=z,
            x=x_labels,
            y=y_labels,
            text=text,
            texttemplate="%{text}",
            colorscale=[[0.0, pal["zero_cell"]], [1.0, pal["one_cell"]]],
            zmin=0,
            zmax=1,
            showscale=False,
            xgap=4,
            ygap=4,
            textfont=dict(color=pal["heat_text"], size=15),
            hovertemplate="ستون: %{x}<br>سطر: %{y}<br>بیت: %{z}<extra></extra>",
        )
    )

    # Outline the syndrome column so it is easy to compare against H's columns.
    fig.add_shape(
        type="rect",
        x0=n_cols - 0.5,
        x1=n_cols + 0.5,
        y0=-0.5,
        y1=n_rows - 0.5,
        line=dict(color=pal["primary_strong"], width=2.5),
        fillcolor="rgba(0, 0, 0, 0)",
        layer="above",
    )

    if located_bit is not None and 1 <= located_bit <= n_cols:
        col_idx = located_bit - 1
        fig.add_shape(
            type="rect",
            x0=col_idx - 0.5,
            x1=col_idx + 0.5,
            y0=-0.5,
            y1=n_rows - 0.5,
            line=dict(color=pal["danger_strong"], width=4),
            fillcolor="rgba(0, 0, 0, 0)",
            layer="above",
        )
        fig.add_annotation(
            x=x_labels[col_idx],
            y=1.12,
            xref="x",
            yref="paper",
            text="تطابق",
            showarrow=False,
            font=dict(color=pal["danger_strong"], size=12, family=_FONT_FAMILY),
        )

    _apply_base_layout(
        fig,
        title=(
            "مقایسه سندروم با ستون‌های ماتریس بررسی توازن"
            f"<br><sup>s = {syn.tolist()}</sup>"
        ),
        dark_mode=dark_mode,
        height=310,
        margin=dict(l=20, r=20, t=86, b=20),
    )
    fig.update_layout(yaxis=dict(autorange="reversed"))
    fig.update_xaxes(
        showgrid=False,
        linecolor=pal["axis"],
        tickfont=dict(color=pal["muted"], size=12),
    )
    fig.update_yaxes(
        showgrid=False,
        linecolor=pal["axis"],
        tickfont=dict(color=pal["muted"], size=12),
    )
    return fig


def plot_network_graph(
    A: np.ndarray,
    node_names: list[str],
    flagged_nodes: set[str] | None = None,
    delta_A: np.ndarray | None = None,
    title: str = "ساختار شبکه",
    *,
    dark_mode: bool = False,
) -> go.Figure:
    """Render an interactive undirected network graph using a circular layout.

    Highlights newly added edges (where ``delta_A > 0``) in crimson dashed
    lines, removed edges (where ``delta_A < 0``) in amber dotted lines, and
    anomalous nodes in red with a larger marker.

    Args:
        A: Symmetric binary adjacency matrix of shape ``(n, n)``.
        node_names: List of node labels of length ``n``.
        flagged_nodes: Optional set of node names flagged as anomalous.
        delta_A: Optional difference matrix ``A_current - A_baseline`` used to
            highlight changed edges.
        title: Chart title.
        dark_mode: Whether to render with a dark theme.

    Returns:
        A configured ``plotly.graph_objects.Figure`` instance.
    """
    n = A.shape[0]
    flagged = flagged_nodes or set()
    pal = _palette(dark_mode)
    angles = np.linspace(0, 2 * np.pi, n, endpoint=False)
    x_coords = np.cos(angles)
    y_coords = np.sin(angles)

    normal_edge_x: list[float | None] = []
    normal_edge_y: list[float | None] = []
    added_edge_x: list[float | None] = []
    added_edge_y: list[float | None] = []
    removed_edge_x: list[float | None] = []
    removed_edge_y: list[float | None] = []

    for i in range(n):
        for j in range(i + 1, n):
            if delta_A is not None and delta_A[i, j] > 0:
                tx, ty = added_edge_x, added_edge_y
            elif delta_A is not None and delta_A[i, j] < 0:
                tx, ty = removed_edge_x, removed_edge_y
            elif A[i, j] == 1:
                tx, ty = normal_edge_x, normal_edge_y
            else:
                continue
            tx.extend([x_coords[i], x_coords[j], None])
            ty.extend([y_coords[i], y_coords[j], None])

    traces: list[go.Scatter] = []
    if normal_edge_x:
        traces.append(
            go.Scatter(
                x=normal_edge_x,
                y=normal_edge_y,
                mode="lines",
                line=dict(width=2, color=pal["baseline_edge"]),
                hoverinfo="skip",
                name="یال عادی",
            )
        )
    if added_edge_x:
        traces.append(
            go.Scatter(
                x=added_edge_x,
                y=added_edge_y,
                mode="lines",
                line=dict(width=3.5, color=pal["danger_strong"], dash="dash"),
                hoverinfo="skip",
                name="یال افزوده‌شده",
            )
        )
    if removed_edge_x:
        traces.append(
            go.Scatter(
                x=removed_edge_x,
                y=removed_edge_y,
                mode="lines",
                line=dict(width=3, color=pal["warning"], dash="dot"),
                hoverinfo="skip",
                name="یال حذف‌شده",
            )
        )

    degrees = np.sum(A, axis=1)
    node_colors = [
        pal["danger_strong"] if name in flagged else pal["primary_strong"]
        for name in node_names
    ]
    node_sizes = [30 if name in flagged else 22 for name in node_names]
    line_widths = [4 if name in flagged else 2 for name in node_names]
    hover_texts = [
        (
            f"<b>{name}</b><br>درجه: {int(deg)}"
            f"<br>وضعیت: {'علامت‌گذاری‌شده' if name in flagged else 'عادی'}"
        )
        for name, deg in zip(node_names, degrees)
    ]

    # Place each label radially outward so labels stay readable when two
    # plots share a row on medium-sized screens. Long device names are
    # shortened in the plot only; hover text still shows the full name.
    text_positions: list[str] = []
    display_names: list[str] = []
    for name, x_val, y_val in zip(node_names, x_coords, y_coords):
        display_names.append(name.replace("Workstation-", "WS-"))
        if abs(x_val) >= abs(y_val) * 0.55:
            text_positions.append("middle right" if x_val > 0 else "middle left")
        else:
            text_positions.append("top center" if y_val > 0 else "bottom center")

    traces.append(
        go.Scatter(
            x=x_coords,
            y=y_coords,
            mode="markers+text",
            text=display_names,
            textposition=text_positions,
            cliponaxis=False,
            textfont=dict(color=pal["text"], size=11, family=_FONT_FAMILY),
            hovertext=hover_texts,
            hoverinfo="text",
            marker=dict(
                size=node_sizes,
                color=node_colors,
                line=dict(width=line_widths, color=pal["node_outline"]),
            ),
            name="دستگاه‌ها",
        )
    )

    fig = go.Figure(data=traces)
    _apply_base_layout(
        fig,
        title=title,
        dark_mode=dark_mode,
        height=410,
        margin=dict(l=20, r=20, t=62, b=58),
    )
    fig.update_layout(
        showlegend=True,
        legend=dict(
            orientation="h",
            yanchor="top",
            y=-0.08,
            xanchor="center",
            x=0.5,
            font=dict(color=pal["muted"], size=11),
            bgcolor="rgba(0, 0, 0, 0)",
        ),
        xaxis=dict(
            showgrid=False,
            zeroline=False,
            showticklabels=False,
            range=[-2.05, 2.05],
            fixedrange=True,
        ),
        yaxis=dict(
            showgrid=False,
            zeroline=False,
            showticklabels=False,
            range=[-1.7, 1.85],
            scaleanchor="x",
            scaleratio=1,
            fixedrange=True,
        ),
    )
    return fig


def plot_degree_comparison(
    node_names: list[str],
    d_baseline: np.ndarray,
    d_current: np.ndarray,
    flagged_nodes: set[str] | None = None,
    *,
    dark_mode: bool = False,
) -> go.Figure:
    """Create a grouped bar chart comparing baseline and current node degrees.

    Args:
        node_names: List of node labels.
        d_baseline: 1D array of baseline node degrees.
        d_current: 1D array of current node degrees.
        flagged_nodes: Optional set of node names to emphasize in red.
        dark_mode: Whether to render with a dark theme.

    Returns:
        A configured ``plotly.graph_objects.Figure`` instance.
    """
    flagged = flagged_nodes or set()
    pal = _palette(dark_mode)
    current_colors = [
        pal["danger_strong"] if name in flagged else pal["cyan"]
        for name in node_names
    ]

    fig = go.Figure(
        data=[
            go.Bar(
                name="درجه پایه",
                x=node_names,
                y=d_baseline,
                marker_color=pal["primary_strong"],
                text=[str(int(v)) for v in d_baseline],
                textposition="outside",
                textfont=dict(color=pal["text"]),
                cliponaxis=False,
            ),
            go.Bar(
                name="درجه فعلی",
                x=node_names,
                y=d_current,
                marker_color=current_colors,
                text=[str(int(v)) for v in d_current],
                textposition="outside",
                textfont=dict(color=pal["text"]),
                cliponaxis=False,
            ),
        ]
    )
    _apply_base_layout(
        fig,
        title="مقایسه درجه گره‌ها",
        dark_mode=dark_mode,
        height=380,
        margin=dict(l=40, r=20, t=62, b=70),
    )
    fig.update_layout(
        barmode="group",
        yaxis_title="درجه",
        xaxis_title="دستگاه",
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.0,
            xanchor="right",
            x=1.0,
            font=dict(color=pal["muted"], size=11),
            bgcolor="rgba(0, 0, 0, 0)",
        ),
    )
    fig.update_xaxes(
        showgrid=False,
        linecolor=pal["axis"],
        tickfont=dict(color=pal["text"], size=11),
    )
    fig.update_yaxes(
        gridcolor=pal["grid"],
        zerolinecolor=pal["axis"],
        dtick=1,
        tickfont=dict(color=pal["muted"], size=11),
    )
    return fig
