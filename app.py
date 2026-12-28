"""LinearSec: پلتفرم تعاملی جبر خطی برای امنیت اطلاعات."""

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
    page_title="LinearSec | جبر خطی در امنیت اطلاعات",
    page_icon="🔐",
    layout="wide",
    initial_sidebar_state="expanded",
)

# استایل راست‌چین (RTL) و فونت فارسی وزیرمتن (با حفظ چپ‌چین برای فرمول‌ها و نمودارها)
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Vazirmatn:wght@300;400;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Vazirmatn', sans-serif !important;
        direction: rtl;
        text-align: right;
    }
    .stMarkdown, .stText, .stAlert, .stRadio, .stSelectbox, .stTextInput, .stMultiSelect {
        direction: rtl;
        text-align: right;
    }
    /* چپ‌چین نگه داشتن فرمول‌های ریاضی، کدها و نمودارهای Plotly */
    .katex, .katex-display, code, pre, .js-plotly-plot {
        direction: ltr !important;
        text-align: left !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def render_home() -> None:
    """نمایش صفحه اصلی و معرفی پلتفرم LinearSec."""
    st.title("🔐 پلتفرم تعاملی LinearSec")
    st.subheader("کاربرد جبر خطی در امنیت اطلاعات")
    st.markdown(
        "**LinearSec** یک آزمایشگاه آموزشی و تعاملی است که ارتباط مفاهیم نظری **جبر خطی** "
        "را با مسائل واقعی **امنیت اطلاعات** نمایش می‌دهد. در این پلتفرم می‌توانید ورودی‌های "
        "مختلف را آزمایش کنید، مراحل محاسبات را گام‌به‌گام ببینید و نتایج را به‌صورت بصری تحلیل کنید."
    )

    st.divider()

    col1, col2, col3 = st.columns(3)
    with col1:
        st.info("### ۱. رمزنگاری هیل (Hill Cipher)\n**دامنه:** $\\mathbb{Z}_{26}$")
        st.markdown(
            "بررسی رمزنگاری بلوکی کلاسیک با استفاده از دترمینان دقیق، ماتریس الحاقی "
            "و معکوس پیمانه‌ای ($C \\equiv KP \\pmod{26}$)."
        )
    with col2:
        st.info("### ۲. کدهای بلوکی خطی\n**دامنه:** $GF(2)$")
        st.markdown(
            "کدگذاری پیام‌های باینری با **Hamming(7,4)**، شبیه‌سازی خطای کانال "
            "و مکان‌یابی خطای تک‌بیتی با سندروم ($s = Hr^T \\pmod 2$)."
        )
    with col3:
        st.info("### ۳. تحلیل ناهنجاری شبکه\n**دامنه:** نظریه گراف")
        st.markdown(
            "مدل‌سازی ارتباطات شبکه با ماتریس مجاورت ($A$) و لاپلاسی ($L = D - A$) "
            "و شناسایی تغییرات غیرمعمول با $\\Delta d$ و $\\|\\Delta A\\|_F$."
        )

    st.divider()
    st.caption(
        "از منوی سمت راست یکی از آزمایشگاه‌ها را انتخاب کنید. تمامی محاسبات آزمایشگاه‌های ۱ و ۲ "
        "با حساب اعداد صحیح دقیق انجام می‌شوند تا هیچ خطای گردکردنی رخ ندهد."
    )


def render_lab_hill_cipher() -> None:
    """نمایش آزمایشگاه ۱: رمزنگاری ماتریسی (Hill Cipher)."""
    st.header("🔑 آزمایشگاه ۱: رمزنگاری ماتریسی (Hill Cipher)")
    st.markdown("فرمول‌های اصلی: $C \\equiv K \\cdot P \\pmod{26}$ و $P \\equiv K^{-1} \\cdot C \\pmod{26}$")

    col_cfg, col_res = st.columns([1, 1.3], gap="large")

    with col_cfg:
        mode_label = st.radio("حالت عملیات", ["رمزگذاری (Encrypt)", "رمزگشایی (Decrypt)"], horizontal=True)
        is_encrypt = "رمزگذاری" in mode_label
        size = st.selectbox("اندازه ماتریس کلید", [2, 3], format_func=lambda x: f"{x}×{x}")

        default_key = (
            [[3, 3], [2, 5]]
            if size == 2
            else [[6, 24, 1], [13, 16, 10], [20, 17, 15]]
        )

        st.markdown("**درایه‌های ماتریس کلید $K$ (اعداد صحیح):**")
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
        default_text = "HI" if (size == 2 and is_encrypt) else ("TC" if size == 2 else "ACT")
        text_input = st.text_input("متن ورودی (فقط حروف انگلیسی A-Z)", value=default_text)
        run_btn = st.button("اجرای الگوریتم هیل", type="primary", use_container_width=True)

    with col_res:
        report = analyze_hill_key(K)
        st.markdown("### تحلیل اعتبار کلید در $\\mathbb{Z}_{26}$")
        m1, m2, m3 = st.columns(3)
        m1.metric("دترمینان det(K)", report.determinant)
        m2.metric("det(K) mod 26", report.det_mod_26)
        m3.metric("gcd(det, 26)", report.gcd_with_26)

        if report.is_valid and report.inverse_key is not None:
            st.success("کلید معتبر است: $\\gcd(\\det(K) \\bmod 26, 26) = 1$ و معکوس پیمانه‌ای وجود دارد.")
            st.latex(matrix_to_latex(report.inverse_key, name=r"K^{-1} \bmod 26"))
        else:
            st.error("کلید نامعتبر است: دترمینان با ۲۶ متباین نیست. لطفاً ماتریس دیگری وارد کنید.")

        if run_btn:
            try:
                result = hill_encrypt(text_input, K) if is_encrypt else hill_decrypt(text_input, K)
                st.divider()
                st.markdown(f"### خروجی ({'رمزگذاری' if is_encrypt else 'رمزگشایی'})")
                st.code(result["output_text"], language="text")
                if is_encrypt and result["pad_count"] > 0:
                    st.caption(
                        f"متن ورودی برای هم‌اندازه شدن با بلوک به '{result['padded_input']}' "
                        f"تبدیل شد ({result['pad_count']} کاراکتر پرکننده اضافه شد)."
                    )

                with st.expander("مشاهده مراحل گام‌به‌گام محاسبات بلوک‌ها", expanded=True):
                    for step in result["steps"]:
                        st.markdown(
                            f"**بلوک {step['block_index']}** (`{step['input_chars']}` ← `{step['output_chars']}`): "
                            f"بردار ورودی `{step['input_vector']}` | حاصل‌ضرب خام `{step['raw_product']}` "
                            f"| پیمانه ۲۶ `{step['output_vector']}`"
                        )
                st.warning(
                    "هشدار علمی و امنیتی: Hill Cipher یک الگوریتم کلاسیک و صرفاً آموزشی است و "
                    "در برابر حمله متن آشکار معلوم (Known-Plaintext Attack) آسیب‌پذیر است؛ بنابراین برای حفاظت از داده‌های واقعی مناسب نیست."
                )
            except (ValueError, TypeError) as exc:
                st.error(f"خطا: {exc}")


def render_lab_error_detection() -> None:
    """نمایش آزمایشگاه ۲: تشخیص و تصحیح خطا (Hamming 7,4)."""
    st.header("📡 آزمایشگاه ۲: تشخیص و تصحیح خطا — کد Hamming(7,4)")
    st.markdown(
        "تمامی محاسبات در میدان متناهی **$GF(2)$** انجام می‌شوند: "
        "کدگذاری $c = mG \\pmod 2$ و محاسبه سندروم $s = Hr^T \\pmod 2$."
    )

    with st.expander("مشاهده ماتریس مولد (G) و ماتریس بررسی توازن (H)"):
        c1, c2 = st.columns(2)
        with c1:
            st.latex(matrix_to_latex(HAMMING_7_4_G, name="G"))
        with c2:
            st.latex(matrix_to_latex(HAMMING_7_4_H, name="H"))
        st.caption("شرط سازگاری و تعامد برقرار است: $G \\cdot H^T \\equiv \\mathbf{0} \\pmod 2$.")

    col_in, col_out = st.columns([1, 1.4], gap="large")
    with col_in:
        msg_bits = st.text_input("پیام باینری ۴ بیتی (m)", value="1011", max_chars=4)
        error_positions = st.multiselect(
            "شبیه‌سازی خطای کانال (انتخاب شماره بیت از ۱ تا ۷)",
            options=[1, 2, 3, 4, 5, 6, 7],
            default=[2],
        )
        run_btn = st.button("اجرای کدگذاری و بررسی خطا", type="primary", use_container_width=True)

    with col_out:
        if run_btn or msg_bits:
            try:
                res = run_linear_block_code(msg_bits, error_positions=error_positions)
                st.markdown("### نتایج گام‌به‌گام")
                st.write(f"**۱. کلمه کد ارسالی ($c = mG \\bmod 2$):** `{res['codeword'].tolist()}`")
                st.write(f"**۲. بردار خطای کانال ($e$):** `{res['error_vector'].tolist()}`")
                st.write(f"**۳. بردار دریافتی ($r = c \\oplus e$):** `{res['received'].tolist()}`")
                st.write(f"**۴. بردار سندروم ($s = Hr^T \\bmod 2$):** `{res['syndrome'].tolist()}`")

                if not res["error_detected"]:
                    st.success("سندروم برابر صفر است (0, 0, 0): خطایی تشخیص داده نشد.")
                else:
                    st.error(
                        f"خطا تشخیص داده شد! سندروم `{res['syndrome'].tolist()}` دقیقاً برابر "
                        f"**ستون {res['located_bit_position']}** از ماتریس H است."
                    )
                    st.write(f"**۵. کلمه کد تصحیح‌شده:** `{res['corrected_codeword'].tolist()}`")
                    st.write(f"**۶. پیام بازیابی‌شده:** `{''.join(map(str, res['recovered_message']))}`")
                    if len(error_positions) > 1:
                        st.warning(
                            "چند بیت هم‌زمان تغییر داده شده‌اند. کد Hamming(7,4) فقط قادر به "
                            "تصحیح مطمئن خطای تک‌بیتی است و در خطاهای چندبیتی ممکن است اصلاح اشتباه انجام دهد."
                        )

                st.info(
                    "نکته علمی: سندروم صفر تضمین قطعی نبود خطا نیست؛ همچنین کدهای بلوکی خطی برای "
                    "مقابله با نویز تصادفی کانال طراحی شده‌اند و جایگزین احراز اصالت رمزنگاری (مانند HMAC) نمی‌شوند."
                )
            except ValueError as exc:
                st.error(f"خطا: {exc}")


def render_lab_network_analysis() -> None:
    """نمایش آزمایشگاه ۳: تحلیل ناهنجاری شبکه با ماتریس‌ها."""
    st.header("🌐 آزمایشگاه ۳: تحلیل ناهنجاری شبکه با ماتریس‌ها")
    st.markdown(
        "مدل‌سازی ارتباطات میان دستگاه‌های شبکه با ماتریس مجاورت ($A$)، ماتریس درجات ($D$) "
        "و ماتریس لاپلاسی ($L = D - A$)."
    )

    scenarios = get_preset_scenarios()
    nodes = scenarios["nodes"]
    A_base = scenarios["baseline"]

    col_ctrl1, col_ctrl2 = st.columns([1.2, 1])
    with col_ctrl1:
        scenario_choice = st.selectbox(
            "سناریوی شبکه فعلی",
            ["وضعیت غیرعادی (شبیه‌سازی پویش پورت)", "وضعیت عادی (مشابه خط پایه)"],
        )
    with col_ctrl2:
        threshold = st.slider("آستانه هشدار تغییر درجه (|Δd|)", min_value=1, max_value=4, value=2)

    A_curr = scenarios["anomalous_port_scan"] if "غیرعادی" in scenario_choice else A_base.copy()
    res = analyze_network_anomaly(A_base, A_curr, node_names=nodes, degree_delta_threshold=threshold)
    flagged_set = {item["node"] for item in res["flagged_nodes"]}

    # شاخص‌های خلاصه
    m1, m2, m3 = st.columns(3)
    m1.metric("نرم فروبنیوس ||ΔA||_F", f"{res['frobenius_norm_delta_A']:.4f}")
    m2.metric("تعداد گره‌های مشکوک", len(res["flagged_nodes"]))
    m3.metric("وضعیت شبکه", "ناهنجاری تشخیص داده شد" if res["has_anomaly"] else "عادی")

    # گراف‌های تعاملی
    g1, g2 = st.columns(2)
    with g1:
        st.plotly_chart(
            plot_network_graph(A_base, nodes, title="شبکه پایه (A₀)"),
            use_container_width=True,
        )
    with g2:
        st.plotly_chart(
            plot_network_graph(
                A_curr,
                nodes,
                flagged_nodes=flagged_set,
                delta_A=res["delta_A"],
                title="شبکه فعلی (A₁)",
            ),
            use_container_width=True,
        )

    st.plotly_chart(
        plot_degree_comparison(nodes, res["degree_baseline"], res["degree_current"]),
        use_container_width=True,
    )

    if res["flagged_nodes"]:
        st.subheader("گزارش گره‌های دارای الگوی غیرمعمول")
        st.dataframe(res["flagged_nodes"], use_container_width=True)

    with st.expander("مشاهده ماتریس‌ها (مجاورت A₁، تفاضل ΔA و لاپلاسی L₁)"):
        mc1, mc2, mc3 = st.columns(3)
        with mc1:
            st.plotly_chart(
                plot_matrix_heatmap(res["A_current"], "ماتریس مجاورت (A₁)", nodes, nodes),
                use_container_width=True,
            )
        with mc2:
            st.plotly_chart(
                plot_matrix_heatmap(res["delta_A"], "ماتریس تفاضل (ΔA)", nodes, nodes, colorscale="Reds"),
                use_container_width=True,
            )
        with mc3:
            st.plotly_chart(
                plot_matrix_heatmap(res["L_current"], "ماتریس لاپلاسی (L₁)", nodes, nodes, colorscale="RdBu"),
                use_container_width=True,
            )

    st.info(
        "توضیح علمی: این آزمایشگاه یک شبیه‌ساز آموزشی بر پایه داده‌های مصنوعی است. "
        "افزایش درجه یک گره نشان‌دهنده ناهنجاری ساختاری در گراف است و به‌تنهایی اثبات قطعی وقوع حمله سایبری نیست."
    )


def main() -> None:
    """تنظیم منوی کناری و هدایت به صفحه انتخاب‌شده."""
    st.sidebar.title("🔐 LinearSec")
    st.sidebar.caption("جبر خطی × امنیت اطلاعات")
    page = st.sidebar.radio(
        "منوی آزمایشگاه‌ها",
        [
            "🏠 صفحه اصلی",
            "🔑 آزمایشگاه ۱: رمزنگاری هیل",
            "📡 آزمایشگاه ۲: کدهای بلوکی خطی",
            "🌐 آزمایشگاه ۳: تحلیل شبکه",
        ],
    )

    if page == "🏠 صفحه اصلی":
        render_home()
    elif page == "🔑 آزمایشگاه ۱: رمزنگاری هیل":
        render_lab_hill_cipher()
    elif page == "📡 آزمایشگاه ۲: کدهای بلوکی خطی":
        render_lab_error_detection()
    elif page == "🌐 آزمایشگاه ۳: تحلیل شبکه":
        render_lab_network_analysis()


if __name__ == "__main__":
    main()
