"""LinearSec: An Interactive Linear Algebra Platform for Information Security."""

import numpy as np
import streamlit as st

from modules.encryption import analyze_hill_key, hill_encrypt, hill_decrypt
from modules.error_detection import (
    HAMMING_7_4_G,
    HAMMING_7_4_H,
    run_linear_block_code,
)
from modules.network_analysis import get_preset_scenarios, analyze_network_anomaly
from core.visualization import (
    matrix_to_latex,
    plot_matrix_heatmap,
    plot_network_graph,
    plot_degree_comparison,
)

st.set_page_config(
    page_title="LinearSec | Linear Algebra for InfoSec",
    page_icon="🔐",
    layout="wide",
    initial_sidebar_state="expanded",
)


def render_home() -> None:
    """Render the LinearSec overview and dashboard landing page."""
    st.title("🔐 LinearSec")
    st.subheader("An Interactive Linear Algebra Platform for Information Security")
    st.markdown(
        "LinearSec bridges theoretical **Linear Algebra** with practical **Information Security** "
        "through three interactive laboratories. Inspect exact modular arithmetic, finite-field "
        "error correction, and graph-based network anomaly detection step by step."
    )

    st.divider()

    col1, col2, col3 = st.columns(3)
    with col1:
        st.info("### 1. Hill Cipher\n**Domain:** $\\mathbb{Z}_{26}$")
        st.markdown(
            "Explore classical block encryption using exact integer determinants, "
            "adjugate matrices, and modular inverses ($C \\equiv KP \\pmod{26}$)."
        )
    with col2:
        st.info("### 2. Linear Block Codes\n**Domain:** $GF(2)$")
        st.markdown(
            "Encode binary messages with **Hamming(7,4)**, inject channel bit-flips, "
            "and localize single-bit errors via syndrome decoding ($s = Hr^T \\pmod 2$)."
        )
    with col3:
        st.info("### 3. Network Analysis\n**Domain:** Graph Theory")
        st.markdown(
            "Model device communications with Adjacency ($A$) and Laplacian ($L = D - A$) "
            "matrices, and detect structural anomalies using $\\Delta d$ and $\\|\\Delta A\\|_F$."
        )

    st.divider()
    st.caption(
        "Use the sidebar on the left to launch any laboratory. All computations in Labs 1 & 2 "
        "use exact integer arithmetic to eliminate floating-point rounding errors."
    )


def render_lab_hill_cipher() -> None:
    """Render Laboratory 1: Matrix-Based Encryption (Hill Cipher)."""
    st.header("Lab 1: Matrix-Based Encryption (Hill Cipher)")
    st.markdown("Formula: $C \\equiv K \\cdot P \\pmod{26}$ and $P \\equiv K^{-1} \\cdot C \\pmod{26}$.")

    col_cfg, col_res = st.columns([1, 1.3], gap="large")

    with col_cfg:
        mode = st.radio("Operation Mode", ["Encrypt", "Decrypt"], horizontal=True)
        size = st.selectbox("Key Matrix Size", [2, 3], format_func=lambda x: f"{x}×{x}")

        default_key = (
            [[3, 3], [2, 5]]
            if size == 2
            else [[6, 24, 1], [13, 16, 10], [20, 17, 15]]
        )

        st.markdown("**Key Matrix $K$ (integers):**")
        key_values = []
        for r in range(size):
            row_cols = st.columns(size)
            row = []
            for c in range(size):
                val = row_cols[c].number_input(
                    f"K[{r+1},{c+1}]",
                    value=int(default_key[r][c]),
                    step=1,
                    key=f"hill_k_{size}_{r}_{c}",
                )
                row.append(int(val))
            key_values.append(row)

        K = np.array(key_values, dtype=np.int64)
        default_text = "HI" if (size == 2 and mode == "Encrypt") else ("TC" if size == 2 else "ACT")
        text_input = st.text_input("Input Text (English letters A-Z)", value=default_text)
        run_btn = st.button("Run Hill Cipher", type="primary", use_container_width=True)

    with col_res:
        report = analyze_hill_key(K)
        st.markdown("### Key Analysis in $\\mathbb{Z}_{26}$")
        m1, m2, m3 = st.columns(3)
        m1.metric("det(K)", report.determinant)
        m2.metric("det(K) mod 26", report.det_mod_26)
        m3.metric("gcd(det, 26)", report.gcd_with_26)

        if report.is_valid and report.inverse_key is not None:
            st.success("Valid Key: $\\gcd(\\det(K) \\bmod 26, 26) = 1$. Modular inverse exists.")
            st.latex(matrix_to_latex(report.inverse_key, name=r"K^{-1} \bmod 26"))
        else:
            st.error("Invalid Key: Determinant is not coprime with 26. Choose another key.")

        if run_btn:
            try:
                result = hill_encrypt(text_input, K) if mode == "Encrypt" else hill_decrypt(text_input, K)
                st.divider()
                st.markdown(f"### Output ({mode})")
                st.code(result["output_text"], language="text")
                if mode == "Encrypt" and result["pad_count"] > 0:
                    st.caption(
                        f"Padded input to '{result['padded_input']}' "
                        f"({result['pad_count']} padding character(s) added)."
                    )

                with st.expander("Step-by-Step Block Calculations", expanded=True):
                    for step in result["steps"]:
                        st.markdown(
                            f"**Block {step['block_index']}** (`{step['input_chars']}` → `{step['output_chars']}`): "
                            f"Input `{step['input_vector']}` → Raw Product `{step['raw_product']}` "
                            f"→ mod 26 `{step['output_vector']}`"
                        )
                st.warning(result["security_notice"])
            except (ValueError, TypeError) as exc:
                st.error(str(exc))


def render_lab_error_detection() -> None:
    """Render Laboratory 2: Error Detection & Correction (Linear Block Codes)."""
    st.header("Lab 2: Error Detection & Correction — Hamming(7,4)")
    st.markdown(
        "All operations are performed over **$GF(2)$**: "
        "Encoding $c = mG \\pmod 2$ and Syndrome $s = Hr^T \\pmod 2$."
    )

    with st.expander("View Generator (G) and Parity-Check (H) Matrices"):
        c1, c2 = st.columns(2)
        with c1:
            st.latex(matrix_to_latex(HAMMING_7_4_G, name="G"))
        with c2:
            st.latex(matrix_to_latex(HAMMING_7_4_H, name="H"))
        st.caption("Orthogonality verified: $G \\cdot H^T \\equiv \\mathbf{0} \\pmod 2$.")

    col_in, col_out = st.columns([1, 1.4], gap="large")
    with col_in:
        msg_bits = st.text_input("4-bit Binary Message (m)", value="1011", max_chars=4)
        error_positions = st.multiselect(
            "Simulate Channel Bit-Flip(s) (1-based position)",
            options=[1, 2, 3, 4, 5, 6, 7],
            default=[2],
        )
        run_btn = st.button("Encode & Decode", type="primary", use_container_width=True)

    with col_out:
        if run_btn or msg_bits:
            try:
                res = run_linear_block_code(msg_bits, error_positions=error_positions)
                st.markdown("### Step-by-Step Results")
                st.write(f"**1. Transmitted Codeword ($c = mG \\bmod 2$):** `{res['codeword'].tolist()}`")
                st.write(f"**2. Channel Error Vector ($e$):** `{res['error_vector'].tolist()}`")
                st.write(f"**3. Received Vector ($r = c \\oplus e$):** `{res['received'].tolist()}`")
                st.write(f"**4. Syndrome ($s = Hr^T \\bmod 2$):** `{res['syndrome'].tolist()}`")

                if not res["error_detected"]:
                    st.success("Syndrome is zero (0, 0, 0): No error detected.")
                else:
                    st.error(
                        f"Error detected! Syndrome `{res['syndrome'].tolist()}` matches "
                        f"column **{res['located_bit_position']}** of H."
                    )
                    st.write(f"**5. Corrected Codeword:** `{res['corrected_codeword'].tolist()}`")
                    st.write(f"**6. Recovered Message:** `{''.join(map(str, res['recovered_message']))}`")
                    if len(error_positions) > 1:
                        st.warning(
                            "Multiple bit-flips were injected. Hamming(7,4) can only reliably "
                            "correct single-bit errors; multi-bit errors may be miscorrected."
                        )

                st.info(res["scientific_note"])
            except ValueError as exc:
                st.error(str(exc))


def render_lab_network_analysis() -> None:
    """Render Laboratory 3: Matrix-Based Network Anomaly Analysis."""
    st.header("Lab 3: Matrix-Based Network Anomaly Analysis")
    st.markdown(
        "Models device communication graphs using Adjacency ($A$), Degree ($D$), "
        "and Laplacian ($L = D - A$) matrices."
    )

    scenarios = get_preset_scenarios()
    nodes = scenarios["nodes"]
    A_base = scenarios["baseline"]

    col_ctrl1, col_ctrl2 = st.columns([1.2, 1])
    with col_ctrl1:
        scenario_choice = st.selectbox(
            "Current Network Scenario",
            ["Anomalous (Simulated Port Scan)", "Normal (Identical to Baseline)"],
        )
    with col_ctrl2:
        threshold = st.slider("Degree Change Threshold (|Δd|)", min_value=1, max_value=4, value=2)

    A_curr = scenarios["anomalous_port_scan"] if "Anomalous" in scenario_choice else A_base.copy()
    res = analyze_network_anomaly(A_base, A_curr, node_names=nodes, degree_delta_threshold=threshold)
    flagged_set = {item["node"] for item in res["flagged_nodes"]}

    # Summary Metrics
    m1, m2, m3 = st.columns(3)
    m1.metric("Frobenius Norm ||ΔA||_F", f"{res['frobenius_norm_delta_A']:.4f}")
    m2.metric("Flagged Nodes", len(res["flagged_nodes"]))
    m3.metric("Status", "Anomaly Detected" if res["has_anomaly"] else "Normal")

    # Interactive Graphs
    g1, g2 = st.columns(2)
    with g1:
        st.plotly_chart(
            plot_network_graph(A_base, nodes, title="Baseline Network (A₀)"),
            use_container_width=True,
        )
    with g2:
        st.plotly_chart(
            plot_network_graph(
                A_curr,
                nodes,
                flagged_nodes=flagged_set,
                delta_A=res["delta_A"],
                title="Current Network (A₁)",
            ),
            use_container_width=True,
        )

    st.plotly_chart(
        plot_degree_comparison(nodes, res["degree_baseline"], res["degree_current"]),
        use_container_width=True,
    )

    if res["flagged_nodes"]:
        st.subheader("Flagged Nodes Report")
        st.dataframe(res["flagged_nodes"], use_container_width=True)

    with st.expander("Inspect Matrices (Adjacency A₁, Difference ΔA, Laplacian L₁)"):
        mc1, mc2, mc3 = st.columns(3)
        with mc1:
            st.plotly_chart(
                plot_matrix_heatmap(res["A_current"], "Adjacency Matrix (A₁)", nodes, nodes),
                use_container_width=True,
            )
        with mc2:
            st.plotly_chart(
                plot_matrix_heatmap(res["delta_A"], "Difference Matrix (ΔA)", nodes, nodes, colorscale="Reds"),
                use_container_width=True,
            )
        with mc3:
            st.plotly_chart(
                plot_matrix_heatmap(res["L_current"], "Laplacian Matrix (L₁)", nodes, nodes, colorscale="RdBu"),
                use_container_width=True,
            )

    st.info(res["disclaimer"])


def main() -> None:
    """Configure sidebar navigation and dispatch to the selected page."""
    st.sidebar.title("🔐 LinearSec")
    st.sidebar.caption("Linear Algebra × InfoSec")
    page = st.sidebar.radio(
        "Navigation",
        [
            "🏠 Overview",
            "🔑 Lab 1: Hill Cipher",
            "📡 Lab 2: Linear Block Codes",
            "🌐 Lab 3: Network Analysis",
        ],
    )

    if page == "🏠 Overview":
        render_home()
    elif page == "🔑 Lab 1: Hill Cipher":
        render_lab_hill_cipher()
    elif page == "📡 Lab 2: Linear Block Codes":
        render_lab_error_detection()
    elif page == "🌐 Lab 3: Network Analysis":
        render_lab_network_analysis()


if __name__ == "__main__":
    main()
