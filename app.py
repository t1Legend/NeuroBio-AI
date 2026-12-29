import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px

from modules.neuron_3d import render_neuron_lab
from modules.neural_signal import simulate_action_potential, make_signal_figures
from modules.brain_3d import create_brain
from modules.brain_connectome import render_connectome_lab
from modules.human_nervous_system_3d import render_human_nervous_system_lab

# =========================================================
# PAGE CONFIG
# =========================================================
st.set_page_config(
    page_title="NeuroBio AI | سامانه تحلیل عصبی",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# =========================================================
# DESIGN + PERSIAN RTL + PRELOADER
# =========================================================
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Vazirmatn:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Vazirmatn', sans-serif !important;
}
.stApp {
    background: #080d12 !important;
    color: #ffffff !important;
    direction: rtl;
}
.stApp p, .stApp label, .stApp span, .stApp li, .stApp small,
.stApp [data-testid="stMarkdownContainer"],
.stApp [data-testid="stMarkdownContainer"] p,
.stApp [data-testid="stMarkdownContainer"] li {
    color: #f2f7f5 !important;
}
.stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp h5 {
    color: #ffffff !important;
}
[data-testid="stCaptionContainer"] { color: #c2d3cd !important; }
[data-testid="stSidebar"] {
    background: #0b151b !important;
    border-left: 1px solid #28644f;
}
[data-testid="stSidebar"] * {
    direction: rtl;
    text-align: right;
    color: #ffffff !important;
}
.metric-card {
    background: linear-gradient(135deg,#10251f,#101a24);
    border: 1px solid #1d6652;
    border-radius: 14px;
    padding: 18px;
    margin-bottom: 10px;
    text-align: right;
}
.metric-title { color: #d0e7df !important; font-size: 13px; }
.metric-value { color: #37f5ad !important; font-size: 27px; font-weight: bold; }
.section-card {
    background: #101a21;
    border: 1px solid #24423e;
    border-radius: 12px;
    padding: 18px;
    margin-bottom: 12px;
    color: #ffffff !important;
}
.section-card p, .section-card h3 { color: #ffffff !important; }
div.stButton > button, [data-testid="stDownloadButton"] button {
    background: #123b32 !important;
    color: #ffffff !important;
    border: 1px solid #28b88b !important;
    border-radius: 9px;
    min-height: 42px;
    font-family: 'Vazirmatn', sans-serif !important;
    width: 100%;
}
div.stButton > button:hover, [data-testid="stDownloadButton"] button:hover {
    background: #1a5848 !important;
    color: #ffffff !important;
    border-color: #4dffbd !important;
}
.stTextInput input, .stTextArea textarea, .stNumberInput input {
    background-color: #14232b !important;
    color: #ffffff !important;
    border: 1px solid #28745e !important;
    border-radius: 8px !important;
    -webkit-text-fill-color: #ffffff !important;
}
.stTextInput input::placeholder, .stTextArea textarea::placeholder {
    color: #a9bdb6 !important;
    -webkit-text-fill-color: #a9bdb6 !important;
}
[data-baseweb="select"] > div {
    background-color: #14232b !important;
    color: #ffffff !important;
    border-color: #28745e !important;
}
[data-baseweb="select"] *, [data-baseweb="menu"] * { color: #ffffff !important; }
[data-baseweb="popover"], [data-baseweb="menu"] { background-color: #14232b !important; }
[data-testid="stRadio"] label, [data-testid="stCheckbox"] label,
.stSlider label { color: #ffffff !important; }
[data-testid="stMetric"] {
    background: #101f27 !important;
    border: 1px solid #28644f !important;
    padding: 12px;
    border-radius: 12px;
}
[data-testid="stMetric"] label, [data-testid="stMetric"] [data-testid="stMetricValue"],
[data-testid="stMetric"] [data-testid="stMetricDelta"] { color: #ffffff !important; }
[data-testid="stFileUploader"] {
    background: #122029 !important;
    border: 1px solid #28644f !important;
    border-radius: 12px !important;
    padding: 12px !important;
}
[data-testid="stFileUploader"] * { color: #ffffff !important; }
[data-testid="stDataFrame"], [data-testid="stDataEditor"] {
    background: #101a21 !important;
    color: #ffffff !important;
}
[data-testid="stAlert"] { border-radius: 10px !important; }
[data-testid="stAlert"] p { color: #ffffff !important; }
[data-testid="stPlotlyChart"] {
    background: linear-gradient(145deg, rgba(16,26,33,0.92), rgba(8,13,18,0.96));
    border: 1px solid rgba(66,245,176,0.20);
    border-radius: 16px;
    padding: 7px;
    box-shadow: 0 0 18px rgba(35,255,173,0.05);
}
hr { border-color: #24443d !important; }

/* Preloader: Bismillah is shown here only */
#neuro-loader {
    position: fixed;
    inset: 0;
    z-index: 999999;
    background: radial-gradient(circle, #102b23 0%, #080d12 65%);
    display: flex;
    flex-direction: column;
    justify-content: center;
    align-items: center;
    animation: loaderDisappear 1s ease 3s forwards;
    pointer-events: none;
}
.loader-brain {
    font-size: 75px;
    filter: drop-shadow(0 0 18px #37f5ad);
    animation: brainPulse 1.4s infinite alternate;
}
.loader-title {
    color: #42f5b0 !important;
    font-size: 27px;
    font-weight: 800;
    margin-top: 15px;
}
.loader-bismillah {
    color: #ffffff !important;
    font-size: 23px;
    margin-bottom: 15px;
}
.loader-subtitle { color: #d0e7df !important; margin-top: 10px; font-size: 13px; }
.loader-bar {
    width: 220px; height: 5px; background: #193a30;
    border-radius: 10px; margin-top: 25px; overflow: hidden;
}
.loader-progress {
    width: 100%; height: 100%; background: #42f5b0;
    transform-origin: right;
    animation: loadProgress 2.7s ease-in-out forwards;
}
@keyframes brainPulse {
    from { transform: scale(0.92); opacity: 0.7; }
    to { transform: scale(1.08); opacity: 1; }
}
@keyframes loadProgress { from { transform: scaleX(0); } to { transform: scaleX(1); } }
@keyframes loaderDisappear { to { opacity: 0; visibility: hidden; } }
</style>

<div id="neuro-loader">
    <div class="loader-bismillah">بسم الله الرحمن الرحیم</div>
    <div class="loader-brain">🧠</div>
    <div class="loader-title">NEUROBIO AI</div>
    <div class="loader-subtitle">سامانه هوشمند تحلیل و شبیه‌سازی شبکه عصبی زیستی</div>
    <div class="loader-bar"><div class="loader-progress"></div></div>
</div>
""", unsafe_allow_html=True)


# =========================================================
# GLOBAL PLOTLY STYLE — NEON / TUBE-LIKE CHARTS
# =========================================================
_original_plotly_chart = st.plotly_chart


def _apply_neon_chart_style(figure):
    """Apply a consistent dark neon style without changing chart types or data."""
    if not hasattr(figure, "update_layout"):
        return figure

    for trace in figure.data:
        trace_type = getattr(trace, "type", "")
        mode = getattr(trace, "mode", "") or ""

        if trace_type in ("scatter", "scatter3d") and "lines" in mode:
            current_line = getattr(trace, "line", None)
            current_color = getattr(current_line, "color", None) if current_line else None
            line_settings = current_line.to_plotly_json() if current_line else {}
            line_settings["color"] = current_color or "#42f5b0"
            line_settings["width"] = max(float(line_settings.get("width", 0) or 0), 5 if trace_type == "scatter3d" else 4)
            trace.line = line_settings

        if trace_type in ("scatter", "scatter3d") and "markers" in mode:
            current_marker = getattr(trace, "marker", None)
            marker_settings = current_marker.to_plotly_json() if current_marker else {}
            marker_settings["line"] = dict(color="#d9fff1", width=1.2)
            trace.marker = marker_settings

    is_3d = any(getattr(trace, "type", "") in ("scatter3d", "surface", "mesh3d") for trace in figure.data)
    figure.update_layout(
        autosize=True,
        height=850 if is_3d else 420,
        template="plotly_dark",
        paper_bgcolor="#080d12",
        plot_bgcolor="#101a21",
        font=dict(family="Vazirmatn, Arial, sans-serif", color="#f2f7f5", size=13),
        title_font=dict(color="#42f5b0", size=18),
        margin=dict(l=25, r=25, t=55, b=30),
        legend=dict(bgcolor="rgba(8,13,18,0.55)", bordercolor="rgba(66,245,176,0.25)", borderwidth=1),
        hoverlabel=dict(bgcolor="#14232b", bordercolor="#42f5b0",
                        font=dict(color="#ffffff", family="Vazirmatn, Arial, sans-serif"))
    )

    if getattr(figure, "layout", None) is not None and not is_3d:
        figure.update_xaxes(gridcolor="rgba(66,245,176,0.10)",
                            zerolinecolor="rgba(66,245,176,0.25)",
                            linecolor="rgba(66,245,176,0.25)")
        figure.update_yaxes(gridcolor="rgba(66,245,176,0.10)",
                            zerolinecolor="rgba(66,245,176,0.25)",
                            linecolor="rgba(66,245,176,0.25)")
    return figure


def _neon_plotly_chart(figure, *args, **kwargs):
    _apply_neon_chart_style(figure)
    return _original_plotly_chart(figure, *args, **kwargs)


st.plotly_chart = _neon_plotly_chart


# =========================================================
# HEADER
# =========================================================
st.markdown("""
<div style="text-align:center; padding:10px;">
    <h1 style="color:#42f5b0 !important; text-align:center;">🧠 NEUROBIO AI</h1>
    <h3 style="color:#ffffff !important; text-align:center;">
        سامانه هوشمند شبیه‌سازی و تحلیل شبکه عصبی زیستی
    </h3>
    <p style="color:#d0e7df !important; text-align:center;">
        بیوانفورماتیک | یادگیری ماشین | علوم اعصاب محاسباتی
    </p>
</div>
<hr>
""", unsafe_allow_html=True)

# =========================================================
# SIDEBAR
# =========================================================
st.sidebar.markdown("""
<h2 style="color:#42f5b0 !important;">🧠 NeuroBio AI</h2>
<p style="color:#ffffff !important;">سامانه پژوهش عصبی</p>
""", unsafe_allow_html=True)

pages = {
    "داشبورد اصلی": "dashboard",
    "آزمایشگاه سه‌بعدی مغز": "brain",
    "نقشه اتصالات مغز (Brain Connectome)": "connectome",
    "آزمایشگاه سه‌بعدی نورون": "neuron",
    "سیستم عصبی کامل بدن (از پا تا مغز)": "human_nervous_system",
    "شبیه‌سازی و تحلیل سیگنال": "signal",
    "پردازش سیگنال": "processing",
    "یادگیری ماشین": "ml",
    "بیوانفورماتیک و DNA": "bio",
    "تحلیل شبکه عصبی": "network",
    "ارتباط ژن و فعالیت عصبی": "integration",
}
selected_page = st.sidebar.radio("انتخاب بخش موردنظر", list(pages.keys()))
page = pages[selected_page]

st.sidebar.divider()
st.sidebar.markdown("### وضعیت سامانه")
st.sidebar.success("موتور تحلیل آماده است")
st.sidebar.caption("نسخه 2.2 | نمونه پژوهشی")

# =========================================================
# DASHBOARD
# =========================================================
if page == "dashboard":
    st.markdown("""
    <div style="text-align:center; margin:8px 0 22px 0; direction:rtl;">
        <div style="color:#42f5b0; font-size:25px; font-weight:800;">
            بسم الله الرحمن الرحیم
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.subheader("داشبورد پژوهشی")
    st.caption("نمای کلی سامانه تحلیل عصبی")
    c1, c2, c3, c4 = st.columns(4)
    metrics = [
        ("نورون‌های نمونه", "۳۰"),
        ("اتصالات شبکه نمونه", "۵۴"),
        ("موتور شبیه‌سازی", "فعال"),
        ("موتور یادگیری ماشین", "آماده")
    ]
    for col, (name, value) in zip([c1, c2, c3, c4], metrics):
        with col:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-title">{name}</div>
                <div class="metric-value">{value}</div>
            </div>
            """, unsafe_allow_html=True)

    st.subheader("نمایش فعالیت عصبی")
    t = np.linspace(0, 100, 1000)
    signal = 0.15 * np.sin(t * 0.8) + 0.04 * np.random.default_rng(42).normal(size=len(t))
    for center in [15, 40, 68, 88]:
        signal += 1.2 * np.exp(-((t - center) / 1.1) ** 2)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=t, y=signal, mode="lines", name="سیگنال نمونه",
                             line=dict(color="#35ffad", width=2)))
    fig.update_layout(template="plotly_dark", paper_bgcolor="#080d12", plot_bgcolor="#101a21",
                      font=dict(color="#ffffff", family="Vazirmatn"), height=350,
                      xaxis_title="زمان", yaxis_title="دامنه سیگنال")
    st.plotly_chart(fig, use_container_width=True)
    st.info("این نمودار داده نمایشی است و ثبت واقعی فعالیت زیستی نیست.")

    st.subheader("ماژول‌های پژوهشی")
    a, b, c = st.columns(3)
    with a:
        st.markdown("### 🧬 بیوانفورماتیک")
        st.write("تحلیل توالی DNA و داده‌های ژنی")
    with b:
        st.markdown("### ⚡ سیگنال عصبی")
        st.write("شبیه‌سازی و پردازش پتانسیل عمل")
    with c:
        st.markdown("### 🤖 هوش مصنوعی")
        st.write("خوشه‌بندی و طبقه‌بندی فعالیت عصبی")

# =========================================================
# 3D BRAIN
# =========================================================
elif page == "brain":
    st.subheader("آزمایشگاه سه‌بعدی مغز")
    st.markdown("""
    <div class="section-card">
        <h3 style="color:#42f5b0 !important;">مدل سه‌بعدی مغز و شبکه عصبی</h3>
        <p>برای اعمال شوک از کنترل‌های زیر استفاده کنید. در حالت شوک، شبکه عصبی و مسیرهای ارتباطی به‌صورت گسترده روشن می‌شوند.</p>
    </div>
    """, unsafe_allow_html=True)

    if "brain_shock_active" not in st.session_state:
        st.session_state.brain_shock_active = False
    c_shock, c_reset, c_space = st.columns([1, 1, 3])
    with c_shock:
        if st.button("⚡ ورود شوک", key="brain_shock_button", use_container_width=True):
            st.session_state.brain_shock_active = True
    with c_reset:
        if st.button("⏹ توقف / بازنشانی", key="brain_reset_button", use_container_width=True):
            st.session_state.brain_shock_active = False

    brain_stimulus = st.slider("شدت شوک الکتریکی ورودی (%)", 0, 100, 85, 5, key="brain_stimulus")
    shock_active = st.session_state.brain_shock_active
    brain_fig = create_brain(stimulus=brain_stimulus, animate=False, shock=shock_active)
    st.plotly_chart(brain_fig, use_container_width=True,
                    config={"scrollZoom": True, "displaylogo": False, "responsive": True})
    st.metric("وضعیت شبکه عصبی", "فعال‌سازی گسترده" if shock_active else "حالت پایه")
    st.metric("شدت تحریک انتخاب‌شده", f"{brain_stimulus}%")
    st.caption("این مدل سه‌بعدی مفهومی و آموزشی است؛ بازسازی MRI یا شبیه‌سازی بالینی نیست. "
               "روشن‌شدن شبکه، نمایش شماتیک انتشار فعالیت عصبی است.")

# =========================================================
# BRAIN CONNECTOME
# =========================================================
elif page == "connectome":
    render_connectome_lab()

# =========================================================
# 3D NEURON — FOUR-PART NEURON LAB
# =========================================================
elif page == "neuron":
    render_neuron_lab()

# =========================================================
# HUMAN NERVOUS SYSTEM — FOOT TO BRAIN
# =========================================================
elif page == "human_nervous_system":
    render_human_nervous_system_lab()

# =========================================================
# SIGNAL ANALYSIS
# =========================================================
elif page == "signal":
    st.subheader("شبیه‌سازی پتانسیل عمل")
    st.caption("مدل ریاضی Hodgkin–Huxley")
    stimulus = st.slider("شدت تحریک نورون", 0.0, 20.0, 10.0, 0.5)
    time_ms, voltage_mv = simulate_action_potential(stimulus=stimulus, duration=40.0)
    selected_time = st.slider("زمان انتخابی سیگنال (میلی‌ثانیه)", 0.0, 40.0, 10.0, 0.5)
    signal_fig, axon_fig = make_signal_figures(time_ms, voltage_mv, selected_time)
    col1, col2 = st.columns(2)
    with col1:
        st.plotly_chart(signal_fig, use_container_width=True)
    with col2:
        st.plotly_chart(axon_fig, use_container_width=True, config={"scrollZoom": True})
    st.subheader("نتایج شبیه‌سازی")
    m1, m2, m3 = st.columns(3)
    m1.metric("بیشینه ولتاژ غشا", f"{np.max(voltage_mv):.2f} mV")
    m2.metric("کمینه ولتاژ غشا", f"{np.min(voltage_mv):.2f} mV")
    m3.metric("زمان انتخاب‌شده", f"{selected_time:.1f} ms")
    st.download_button("دانلود داده‌های شبیه‌سازی CSV",
                       pd.DataFrame({"Time_ms": time_ms, "Voltage_mV": voltage_mv}).to_csv(index=False).encode("utf-8"),
                       "neural_simulation.csv", "text/csv")
    st.caption("مدل Hodgkin–Huxley در این پیاده‌سازی ولتاژ غشا را شبیه‌سازی می‌کند. "
               "نشانگر سه‌بعدی آکسون نمایش شماتیک است، نه شبیه‌سازی انتشار فضایی.")

# =========================================================
# SIGNAL PROCESSING
# =========================================================
elif page == "processing":
    st.subheader("پردازش سیگنال عصبی")
    from modules.signal_processing import process_neural_signal, create_signal_processing_figure
    from modules.signal_features import extract_signal_features

    stimulus = st.slider("شدت تحریک برای تولید سیگنال", 0.0, 20.0, 10.0, 0.5, key="processing_stimulus")
    noise_level = st.slider("میزان نویز", 0.0, 10.0, 2.0, 0.5, key="processing_noise")
    cutoff = st.slider("فرکانس قطع فیلتر", 100.0, 2000.0, 1000.0, 50.0, key="processing_cutoff")
    time_ms, voltage_mv = simulate_action_potential(stimulus=stimulus, duration=40.0)

    if st.button("اجرای پردازش سیگنال"):
        try:
            original = voltage_mv.copy()
            noisy, filtered = process_neural_signal(time_ms, original, noise_level=noise_level, cutoff_hz=cutoff)
            fig = create_signal_processing_figure(time_ms, original, noisy, filtered)
            st.plotly_chart(fig, use_container_width=True)

            original_features = extract_signal_features(time_ms, original)
            noisy_features = extract_signal_features(time_ms, noisy)
            filtered_features = extract_signal_features(time_ms, filtered)

            st.markdown("### مقایسه نتایج پردازش")
            c1, c2, c3 = st.columns(3)
            with c1:
                st.markdown("#### سیگنال اصلی")
                st.metric("بیشینه ولتاژ", f"{original_features['maximum_voltage']:.2f} mV")
                st.metric("تعداد اسپایک", original_features["spike_count"])
            with c2:
                st.markdown("#### سیگنال نویزی")
                st.metric("بیشینه ولتاژ", f"{noisy_features['maximum_voltage']:.2f} mV")
                st.metric("تعداد اسپایک", noisy_features["spike_count"])
            with c3:
                st.markdown("#### سیگنال فیلترشده")
                st.metric("بیشینه ولتاژ", f"{filtered_features['maximum_voltage']:.2f} mV")
                st.metric("تعداد اسپایک", filtered_features["spike_count"])

            noisy_mse = np.mean((original - noisy) ** 2)
            filtered_mse = np.mean((original - filtered) ** 2)
            st.markdown("### ارزیابی کیفیت فیلتر")
            m1, m2 = st.columns(2)
            m1.metric("خطای سیگنال نویزی (MSE)", f"{noisy_mse:.4f}")
            m2.metric("خطای سیگنال فیلترشده (MSE)", f"{filtered_mse:.4f}")
            if noisy_mse > 0:
                improvement = ((noisy_mse - filtered_mse) / noisy_mse) * 100
                st.metric("میزان کاهش خطا", f"{improvement:.2f}%")

            output = pd.DataFrame({"Time_ms": time_ms, "Original": original, "Noisy": noisy, "Filtered": filtered})
            st.download_button("دانلود نتایج پردازش CSV", output.to_csv(index=False).encode("utf-8"),
                               "processed_neural_signal.csv", "text/csv")
            st.success("پردازش سیگنال با موفقیت انجام شد.")
        except Exception as error:
            st.error(f"خطا در پردازش سیگنال: {error}")

# =========================================================
# MACHINE LEARNING
# =========================================================
elif page == "ml":
    st.subheader("آزمایشگاه یادگیری ماشین")
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
    from sklearn.cluster import KMeans
    from sklearn.preprocessing import StandardScaler
    from modules.signal_features import extract_signal_features

    method = st.selectbox("روش تحلیل را انتخاب کنید",
                          ["طبقه‌بندی Random Forest", "خوشه‌بندی K-Means", "ارزیابی مدل"])
    if st.button("اجرای تحلیل هوش مصنوعی"):
        with st.spinner("در حال تولید داده و اجرای مدل..."):
            levels = np.linspace(0, 20, 101)
            records = []
            for level in levels:
                tm, vm = simulate_action_potential(stimulus=float(level), duration=40.0)
                features = extract_signal_features(tm, vm)
                records.append({
                    "Mean Voltage": features["mean_voltage"],
                    "Maximum Voltage": features["maximum_voltage"],
                    "Minimum Voltage": features["minimum_voltage"],
                    "Standard Deviation": features["standard_deviation"],
                    "Spike Count": features["spike_count"]
                })
            data = pd.DataFrame(records)
            feature_columns = ["Mean Voltage", "Maximum Voltage", "Minimum Voltage", "Standard Deviation"]
            X = data[feature_columns]
            y = (data["Spike Count"] > 0).astype(int)

            if method == "خوشه‌بندی K-Means":
                scaler = StandardScaler()
                X_scaled = scaler.fit_transform(X)
                model = KMeans(n_clusters=2, random_state=42, n_init=10)
                data["Cluster"] = model.fit_predict(X_scaled)
                st.success("خوشه‌بندی با موفقیت انجام شد")
                st.dataframe(data, use_container_width=True)
                fig = px.scatter(data, x="Maximum Voltage", y="Standard Deviation", color="Cluster",
                                 template="plotly_dark", title="خوشه‌بندی فعالیت نورونی", height=460)
                fig.update_layout(autosize=True, margin=dict(l=35, r=25, t=70, b=70))
                st.plotly_chart(fig, use_container_width=True)
                st.download_button("دانلود داده خوشه‌بندی", data.to_csv(index=False).encode("utf-8"),
                                   "neural_clusters.csv", "text/csv")
            elif y.nunique() < 2 or y.value_counts().min() < 2:
                st.error("تعداد نمونه‌های هر کلاس برای ارزیابی کافی نیست.")
            else:
                X_train, X_test, y_train, y_test = train_test_split(
                    X, y, test_size=0.25, random_state=42, stratify=y
                )
                model = RandomForestClassifier(n_estimators=100, max_depth=4,
                                               random_state=42, class_weight="balanced")
                model.fit(X_train, y_train)
                predictions = model.predict(X_test)
                accuracy = accuracy_score(y_test, predictions)
                st.success("آموزش و ارزیابی مدل انجام شد")
                st.metric("دقت مدل روی داده تست", f"{accuracy * 100:.2f}%")
                matrix = confusion_matrix(y_test, predictions, labels=[0, 1])
                matrix_df = pd.DataFrame(matrix,
                                          index=["واقعی: بدون اسپایک", "واقعی: اسپایک"],
                                          columns=["پیش‌بینی: بدون اسپایک", "پیش‌بینی: اسپایک"])
                st.markdown("### ماتریس خطا")
                st.dataframe(matrix_df, use_container_width=True)
                report = classification_report(
                    y_test, predictions, labels=[0, 1],
                    target_names=["بدون پتانسیل عمل", "دارای پتانسیل عمل"],
                    output_dict=True, zero_division=0
                )
                st.markdown("### گزارش طبقه‌بندی")
                st.dataframe(pd.DataFrame(report).T, use_container_width=True)
                importance = pd.DataFrame({"Feature": feature_columns, "Importance": model.feature_importances_})
                st.markdown("### اهمیت ویژگی‌ها")
                st.dataframe(importance, use_container_width=True)
                fig = go.Figure()
                tube_colors = ["#42f5b0", "#7c83ff", "#ffb347", "#ff5f9e"]
                for idx, row in importance.iterrows():
                    x_value = row["Feature"]
                    y_value = float(row["Importance"])
                    color = tube_colors[idx % len(tube_colors)]
                    fig.add_trace(go.Scatter(x=[x_value, x_value], y=[0, y_value], mode="lines",
                                             line=dict(color=color, width=34), opacity=0.18,
                                             hoverinfo="skip", showlegend=False))
                    fig.add_trace(go.Scatter(x=[x_value, x_value], y=[0, y_value], mode="lines+markers",
                                             line=dict(color=color, width=18),
                                             marker=dict(size=3, color="#ffffff", line=dict(width=0)),
                                             name=str(x_value),
                                             hovertemplate="%{x}<br>Importance: %{y:.3f}<extra></extra>"))
                fig.update_layout(title="اهمیت ویژگی‌های مدل", template="plotly_dark", height=480,
                                  autosize=True, showlegend=False, xaxis_title="Feature",
                                  yaxis_title="Importance",
                                  yaxis=dict(range=[0, max(importance["Importance"]) * 1.18]),
                                  margin=dict(l=45, r=30, t=70, b=95), bargap=0.35)
                st.plotly_chart(fig, use_container_width=True)
                st.download_button("دانلود مجموعه داده ارزیابی", data.to_csv(index=False).encode("utf-8"),
                                   "neural_evaluation_dataset.csv", "text/csv")
                st.warning("این ارزیابی بر اساس داده‌های شبیه‌سازی‌شده است؛ "
                           "عملکرد مدل روی داده واقعی باید جداگانه بررسی شود.")

# =========================================================
# BIOINFORMATICS
# =========================================================
elif page == "bio":
    st.subheader("آزمایشگاه بیوانفورماتیک")
    from modules.bioinformatics import analyze_dna_sequence

    st.markdown("### تحلیل توالی DNA")
    sequence = st.text_area(
        "توالی DNA را وارد کنید",
        value="ATGCGTACGTTAGCGATCGATGCTAGCTAGCGATCGTACGATCGATGCGTACGTAGCTAGCATG",
        height=130
    )
    motifs_text = st.text_input("موتیف‌های مورد جست‌وجو (با کاما جدا کنید)", "ATG,TATA,CG")

    if st.button("تحلیل توالی DNA"):
        try:
            motifs = [item.strip() for item in motifs_text.split(",") if item.strip()]
            results = analyze_dna_sequence(sequence, motifs=motifs)
            st.success("تحلیل توالی با موفقیت انجام شد")
            c1, c2, c3 = st.columns(3)
            c1.metric("طول توالی", results["Sequence Length"])
            c2.metric("درصد GC", f"{results['GC Percentage']}%")
            c3.metric("درصد AT", f"{results['AT Percentage']}%")
            counts = pd.DataFrame({
                "نوکلئوتید": ["A", "T", "G", "C"],
                "تعداد": [results["A Count"], results["T Count"], results["G Count"], results["C Count"]]
            })
            fig = px.bar(counts, x="نوکلئوتید", y="تعداد", color="نوکلئوتید",
                         template="plotly_dark", title="توزیع نوکلئوتیدها")
            st.plotly_chart(fig, use_container_width=True)
            motif_df = pd.DataFrame(list(results["Motif Counts"].items()), columns=["Motif", "Count"])
            st.markdown("### نتایج موتیف‌ها")
            st.dataframe(motif_df, use_container_width=True)
            csv_data = pd.DataFrame([{"Metric": key, "Value": str(value)} for key, value in results.items()])
            st.download_button("دانلود نتایج تحلیل DNA", csv_data.to_csv(index=False).encode("utf-8"),
                               "dna_analysis.csv", "text/csv")
        except Exception as error:
            st.error(f"خطا در تحلیل توالی: {error}")

    st.divider()
    st.markdown("### تحلیل فایل بیان ژن")
    uploaded = st.file_uploader("فایل CSV بیان ژن را وارد کنید", type=["csv"], key="gene_expression_file")
    if uploaded is not None:
        try:
            df = pd.read_csv(uploaded)
            st.success("فایل با موفقیت بارگذاری شد")
            st.write("ابعاد داده:", df.shape)
            st.dataframe(df.head(30), use_container_width=True)
            numeric = df.select_dtypes(include=np.number)
            if not numeric.empty:
                st.markdown("### خلاصه آماری")
                st.dataframe(numeric.describe().T, use_container_width=True)
                selected_column = st.selectbox("انتخاب ستون برای نمودار", numeric.columns)
                fig = px.histogram(df, x=selected_column, template="plotly_dark",
                                   title="توزیع داده انتخاب‌شده")
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.warning("ستون عددی در فایل پیدا نشد.")
        except Exception as error:
            st.error(f"خطا در خواندن فایل: {error}")

# =========================================================
# NEURAL NETWORK ANALYSIS
# =========================================================
elif page == "network":
    st.subheader("تحلیل شبکه عصبی")
    from modules.neural_network import (
        create_neural_network, analyze_neural_network,
        create_neural_network_figure
    )
    number_nodes = st.slider("تعداد نورون‌ها", 5, 100, 30)
    probability = st.slider("احتمال اتصال نورون‌ها", 0.05, 0.8, 0.12, 0.01)
    if st.button("ساخت و تحلیل شبکه عصبی"):
        graph, nodes, degrees = create_neural_network(
            neuron_count=number_nodes, connection_probability=probability
        )
        results, summary = analyze_neural_network(graph, degrees)
        fig = create_neural_network_figure(graph, nodes, degrees)
        st.plotly_chart(fig, use_container_width=True, config={"scrollZoom": True})
        st.markdown("### شاخص‌های شبکه")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("تعداد نورون‌ها", summary["Neuron Count"])
        c2.metric("تعداد اتصالات", summary["Connection Count"])
        c3.metric("میانگین اتصالات", f"{summary['Average Connections']:.2f}")
        c4.metric("اجزای متصل", summary["Connected Components"])
        st.metric("تراکم شبکه", f"{summary['Network Density']:.3f}")
        st.markdown("### جزئیات نورون‌ها")
        st.dataframe(results, use_container_width=True)
        st.download_button("دانلود تحلیل شبکه CSV", results.to_csv(index=False).encode("utf-8"),
                           "neural_network_analysis.csv", "text/csv")
        st.caption("این شبکه تصادفی و شبیه‌سازی‌شده است و داده ثبت‌شده زیستی نیست.")

# =========================================================
# GENE - NEURAL INTEGRATION
# =========================================================
elif page == "integration":
    st.subheader("ارتباط داده‌های ژنی و فعالیت عصبی")
    from modules.gene_neural_integration import (
        create_integration_dataset, calculate_gene_neural_correlation,
        create_correlation_figure
    )
    sample_count = st.slider("تعداد نمونه‌های شبیه‌سازی", 30, 500, 100, 10)
    if st.button("اجرای تحلیل یکپارچه"):
        data = create_integration_dataset(sample_count=sample_count)
        correlation = calculate_gene_neural_correlation(data)
        st.success("تحلیل یکپارچه انجام شد")
        st.markdown("### مجموعه داده")
        st.dataframe(data.head(30), use_container_width=True)
        st.markdown("### ماتریس همبستگی")
        st.dataframe(correlation.round(3), use_container_width=True)
        fig = create_correlation_figure(correlation)
        st.plotly_chart(fig, use_container_width=True)
        st.download_button("دانلود مجموعه داده", data.to_csv(index=False).encode("utf-8"),
                           "gene_neural_dataset.csv", "text/csv")
        st.download_button("دانلود ماتریس همبستگی", correlation.to_csv().encode("utf-8"),
                           "gene_neural_correlation.csv", "text/csv")
        st.warning("این داده‌ها شبیه‌سازی‌شده هستند. همبستگی آماری به معنی "
                   "رابطه علت و معلولی یا اثبات ارتباط زیستی واقعی نیست.")

# =========================================================
# FOOTER
# =========================================================
st.divider()
st.markdown("""
<div style="text-align:center; padding:12px;">
    <h4 style="color:#42f5b0 !important; text-align:center;">🧠 NEUROBIO AI</h4>
    <p style="color:#d0e7df !important; text-align:center;">
        سامانه پژوهشی تحلیل و شبیه‌سازی شبکه عصبی زیستی
    </p>
</div>
""", unsafe_allow_html=True)
