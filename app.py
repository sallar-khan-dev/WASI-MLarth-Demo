from pathlib import Path
import pandas as pd
import streamlit as st
import altair as alt
import base64


st.set_page_config(page_title="WASI-MLarth Runtime Benchmarking-Demo", page_icon="⚡", layout="wide")

st.set_page_config(
    page_title="WASI-MLarth Runtime Benchmark-Demo",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="collapsed",
)


DEFAULT_CSV = Path(__file__).with_name("benchmark_results_unified.csv")
LOGO_PATH = Path(__file__).with_name("hpcNexus_logo.png")


def get_base64_image(image_path: Path):
    with open(image_path, "rb") as f:
        return base64.b64encode(f.read()).decode()


logo_base64 = None
if LOGO_PATH.exists():
    try:
        logo_base64 = get_base64_image(LOGO_PATH)
    except Exception:
        logo_base64 = None


RUNTIME_ORDER = [
    "native",
    "wasmtime_jit", "wasmtime_aot", "wasmtime_winch",
    "wasmer_cranelift", "wasmer_llvm", "wasmer_v8",
    "wasmedge_aot",
    "wamr_aot", "wamr_fast_interp", "wamr_interp",
    "wazero", "wasm3", "wasmi",
]

WORKLOAD_LABELS = {
    "logistic_regression": "Logistic Regression",
    "naive_bayes": "Naive Bayes",
    "kmeans": "KMeans",
    "decision_tree": "Decision Tree",
    "matrix_multiplication": "Matrix Multiplication",
    "two_mm": "2mm",
    "correlation": "Correlation",
    "covariance": "Covariance",
}

ML_WORKLOADS = {"logistic_regression", "naive_bayes", "kmeans", "decision_tree"}

st.markdown(
    """
    <style>
    .stApp {
        background:
          radial-gradient(circle at 12% 18%, rgba(56, 189, 248, 0.20), transparent 24%),
          radial-gradient(circle at 88% 14%, rgba(37, 99, 235, 0.22), transparent 26%),
          radial-gradient(circle at 70% 78%, rgba(59, 130, 246, 0.18), transparent 24%),
          linear-gradient(135deg, #06172f 0%, #0b2f63 48%, #0f4c81 100%);
        background-size: 180% 180%;
        animation: appGradientShift 18s ease infinite;
    }
    .block-container {
        padding-top: 0.8rem;
        padding-bottom: 1.6rem;
        max-width: 1400px;
    }
    [data-testid="stHeader"] {background: rgba(0,0,0,0);}
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, rgba(7, 27, 53, 0.95), rgba(9, 40, 85, 0.93));
        border-right: 1px solid rgba(147, 197, 253, 0.14);
    }
    .hero {
        padding: 1rem 1.05rem;
        border-radius: 22px;
        background: linear-gradient(135deg, rgba(96, 165, 250, 0.16), rgba(14, 165, 233, 0.10));
        border: 1px solid rgba(147, 197, 253, 0.18);
        box-shadow: 0 18px 40px rgba(2, 8, 23, 0.30);
        backdrop-filter: blur(14px);
        margin-bottom: 0.85rem;
        animation: fadeInUp 0.7s ease-out;
    }
    .hero-flex {
        display:flex;
        justify-content:space-between;
        align-items:center;
        gap:1rem;
        flex-wrap:wrap;
    }
    .hero-left {
        flex: 1 1 640px;
        min-width: 0;
    }
    .hero-logo {
        flex: 0 1 150px;
        min-width: 110px;
        display:flex;
        justify-content:center;
        align-items:center;
        padding-left: 1rem;
        border-left: 1px solid rgba(191,219,254,0.22);
    }
    .hero-logo img {
        width: min(130px, 100%);
        height: auto;
        display:block;
        filter: drop-shadow(0 0 10px rgba(56, 189, 248, 0.35));
    }
    .hero-title-wrap {
        display:flex;
        align-items:flex-start;
        gap:12px;
    }
    .hero-icon {
        width: 28px;
        height: 28px;
        flex-shrink: 0;
        margin-top: 2px;
    }
    .hero-icon svg {
        width: 100%;
        height: 100%;
        overflow: visible;
    }
    .hero h1 {
        margin:0;
        line-height:1.18;
        font-size: clamp(1.15rem, 2.4vw, 2.2rem);
    }
    .hero-subtitle {
        margin-top:0.35rem;
        opacity:0.88;
        font-size: clamp(0.88rem, 1.4vw, 1rem);
    }
    .node-core { filter: drop-shadow(0 0 5px rgba(125, 211, 252, 0.35)); }
    .node-1 { animation: nodePulse 2.2s ease-in-out infinite; transform-origin: 6px 6px; }
    .node-2 { animation: nodePulse 2.2s ease-in-out infinite 0.35s; transform-origin: 18px 6px; }
    .node-3 { animation: nodePulse 2.2s ease-in-out infinite 0.7s; transform-origin: 12px 18px; }
    .link-1 { animation: linkGlow 2.2s ease-in-out infinite; }
    .link-2 { animation: linkGlow 2.2s ease-in-out infinite 0.35s; }
    .glass-card {
        border-radius: 20px;
        padding: 0.9rem 1rem;
        background: linear-gradient(180deg, rgba(255,255,255,0.07), rgba(255,255,255,0.04));
        border: 1px solid rgba(191, 219, 254, 0.16);
        box-shadow: 0 16px 36px rgba(2, 8, 23, 0.25);
        backdrop-filter: blur(12px);
        animation: fadeInUp 0.75s ease-out;
    }
    .metric-chip {
        border-radius: 18px;
        padding: 0.85rem 0.9rem;
        background: linear-gradient(135deg, rgba(255,255,255,0.09), rgba(255,255,255,0.04));
        border: 1px solid rgba(191, 219, 254, 0.14);
        box-shadow: 0 14px 32px rgba(2, 8, 23, 0.22);
        backdrop-filter: blur(12px);
        animation: floatCard 5.8s ease-in-out infinite;
        min-height: 120px;
    }
    .metric-label {font-size: 0.88rem; opacity: 0.86; margin-bottom: 0.2rem;}
    .metric-value {
        font-size: clamp(1.2rem, 2.8vw, 1.7rem);
        font-weight: 700;
        line-height: 1.15;
        word-break: break-word;
    }
    .metric-sub {font-size: 0.78rem; opacity: 0.75; margin-top: 0.18rem;}
    .selected-runtime {
        display: inline-block;
        padding: 0.28rem 0.62rem;
        border-radius: 999px;
        background: rgba(59,130,246,0.18);
        border: 1px solid rgba(96,165,250,0.35);
        margin-left: 0.35rem;
        animation: pulseGlow 2s infinite;
    }
    .ring-grid {
        display:grid;
        grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
        gap: 14px;
        margin-top: 0.35rem;
    }
    .ring-card {
        width: 100%;
        min-height: 182px;
        border-radius: 20px;
        padding: 0.9rem 0.75rem 0.8rem;
        text-align:center;
        background: linear-gradient(180deg, rgba(255,255,255,0.08), rgba(255,255,255,0.035));
        border: 1px solid rgba(191, 219, 254, 0.15);
        box-shadow: 0 16px 34px rgba(2, 8, 23, 0.22);
        backdrop-filter: blur(12px);
        animation: fadeInUp .8s ease-out;
        box-sizing: border-box;
    }
    .ring {
        --p: 0;
        width: 96px;
        height: 96px;
        margin: 0.35rem auto 0.65rem;
        border-radius: 50%;
        position: relative;
        background: conic-gradient(#7dd3fc calc(var(--p) * 1%), rgba(255,255,255,0.10) 0);
        animation: growRing 1.4s ease-out forwards;
    }
    .ring::before {
        content: "";
        position: absolute;
        inset: 10px;
        border-radius: 50%;
        background: rgba(6, 23, 47, 0.95);
        box-shadow: inset 0 0 0 1px rgba(191,219,254,0.10);
    }
    .ring-text {
        position:absolute;
        inset:0;
        display:flex;
        align-items:center;
        justify-content:center;
        font-size:0.96rem;
        font-weight:700;
        z-index:2;
    }
    .ring-label {font-size:0.88rem; font-weight:600; margin-bottom:0.18rem;}
    .ring-sub {font-size:0.78rem; opacity:0.74;}
    .best-award {
        padding: 0.95rem 1rem;
        border-radius: 22px;
        background: linear-gradient(135deg, rgba(255,215,0,0.98), rgba(251,191,36,0.94), rgba(245,158,11,0.96));
        color: #2b1700;
        border: 1px solid rgba(255,255,255,0.45);
        box-shadow: 0 16px 38px rgba(245, 158, 11, 0.35), 0 0 22px rgba(255,215,0,0.28);
        animation: awardGlow 2.4s ease-in-out infinite alternate;
        margin-bottom: 0.9rem;
    }
    .best-award-title {font-size: 0.82rem; letter-spacing: 0.08em; font-weight: 800; text-transform: uppercase; opacity: 0.9;}
    .best-award-runtime {font-size: clamp(1.35rem, 4vw, 1.9rem); font-weight: 800; line-height: 1.1; margin: 0.18rem 0 0.3rem;}
    .best-award-sub {font-size: 0.9rem; opacity: 0.9;}
    .tiny-footer {
        text-align:center;
        opacity:0.72;
        font-size:0.78rem;
        margin-top:1.3rem;
        padding-top:0.55rem;
    }
    @media (max-width: 900px) {
        .block-container { padding-top: 0.6rem; padding-bottom: 1.2rem; }
        .hero { padding: 0.9rem 0.9rem; }
        .hero-logo {
            border-left: none;
            padding-left: 0;
            justify-content:flex-start;
        }
    }
    @media (max-width: 640px) {
        .hero-title-wrap { gap: 10px; }
        .hero-icon { width: 24px; height: 24px; }
        .metric-chip { min-height: 106px; padding: 0.75rem 0.8rem; }
        .glass-card { padding: 0.8rem 0.85rem; }
        .best-award { padding: 0.9rem 0.85rem; }
        .best-award-sub { font-size: 0.84rem; }
        .ring-grid {
            grid-template-columns: repeat(2, minmax(0, 1fr));
            gap: 10px;
        }
        .ring-card {
            min-height: 160px;
            padding: 0.7rem 0.5rem 0.7rem;
        }
        .ring { width: 82px; height: 82px; margin-bottom: 0.55rem; }
        .ring::before { inset: 9px; }
        .ring-text { font-size: 0.82rem; }
    }
    @keyframes fadeInUp {
        from { opacity: 0; transform: translateY(12px); }
        to { opacity: 1; transform: translateY(0); }
    }
    @keyframes pulseGlow {
        0% { box-shadow: 0 0 0 0 rgba(96,165,250,0.30); }
        70% { box-shadow: 0 0 0 12px rgba(96,165,250,0); }
        100% { box-shadow: 0 0 0 0 rgba(96,165,250,0); }
    }
    @keyframes floatCard {
        0%, 100% { transform: translateY(0px); }
        50% { transform: translateY(-6px); }
    }
    @keyframes appGradientShift {
        0% { background-position: 0% 50%; }
        50% { background-position: 100% 50%; }
        100% { background-position: 0% 50%; }
    }
    @keyframes growRing {
        from { transform: scale(0.82); filter: saturate(0.85); }
        to { transform: scale(1); filter: saturate(1); }
    }
    @keyframes awardGlow {
        from { box-shadow: 0 16px 38px rgba(245, 158, 11, 0.28), 0 0 8px rgba(255,215,0,0.18); }
        to { box-shadow: 0 20px 46px rgba(245, 158, 11, 0.42), 0 0 22px rgba(255,215,0,0.34); }
    }
    @keyframes nodePulse {
        0%, 100% { transform: scale(1); opacity: 0.95; }
        50% { transform: scale(1.18); opacity: 1; }
    }
    @keyframes linkGlow {
        0%, 100% { opacity: 0.55; filter: drop-shadow(0 0 0 rgba(14,165,233,0)); }
        50% { opacity: 1; filter: drop-shadow(0 0 4px rgba(14,165,233,0.55)); }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def load_data(uploaded_file):
    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)
    else:
        df = pd.read_csv(DEFAULT_CSV)
    required = {"workload", "category", "runtime", "dataset_size", "execution_time_s", "dynamic_energy_j"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    for col in ["accuracy", "precision", "recall", "f1_score"]:
        if col not in df.columns:
            df[col] = pd.NA
    df["runtime"] = pd.Categorical(df["runtime"], categories=RUNTIME_ORDER, ordered=True)
    df["workload_label"] = df["workload"].map(WORKLOAD_LABELS).fillna(df["workload"])
    return df.sort_values(["workload", "dataset_size", "runtime"])


def fmt_num(val, digits=4, suffix=""):
    if pd.isna(val):
        return "—"
    return f"{val:.{digits}f}{suffix}"


def metric_tile(label, value, sub=""):
    st.markdown(
        f"""
        <div class="metric-chip">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
            <div class="metric-sub">{sub}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def metric_ring(label, value, sub=""):
    if pd.isna(value):
        display = "—"
        pct = 0
    else:
        pct = max(0, min(100, float(value) * 100))
        display = f"{float(value):.4f}"
    return f"""
        <div class="ring-card">
            <div class="ring-label">{label}</div>
            <div class="ring" style="--p:{pct};">
                <div class="ring-text">{display}</div>
            </div>
            <div class="ring-sub">{sub}</div>
        </div>
    """


def make_compare_table(df, workload, dataset_size):
    sub = df[(df["workload"] == workload) & (df["dataset_size"] == dataset_size)].copy()
    native = sub[sub["runtime"] == "native"]
    native_time = native["execution_time_s"].iloc[0] if not native.empty else None
    native_energy = native["dynamic_energy_j"].iloc[0] if not native.empty else None
    if native_time:
        sub["slowdown_vs_native"] = sub["execution_time_s"] / native_time
    else:
        sub["slowdown_vs_native"] = pd.NA
    if native_energy:
        sub["energy_overhead_vs_native"] = sub["dynamic_energy_j"] / native_energy
    else:
        sub["energy_overhead_vs_native"] = pd.NA
    sub["efficiency_score"] = 1 / (sub["execution_time_s"] * sub["dynamic_energy_j"])
    return sub.sort_values(["execution_time_s", "dynamic_energy_j"])


st.markdown(
    f"""
    <div class="hero">
        <div class="hero-flex">
            <div class="hero-left">
                <div class="hero-title-wrap">
                    <div class="hero-icon" aria-hidden="true">
                        <svg viewBox="0 0 24 24" fill="none" xmlns="http://www.w3.org/2000/svg">
                            <line class="link-1" x1="6" y1="6" x2="12" y2="18" stroke="#0ea5e9" stroke-width="1.5" stroke-linecap="round"/>
                            <line class="link-2" x1="18" y1="6" x2="12" y2="18" stroke="#0ea5e9" stroke-width="1.5" stroke-linecap="round"/>
                            <circle class="node-core node-1" cx="6" cy="6" r="2" fill="#7dd3fc"/>
                            <circle class="node-core node-2" cx="18" cy="6" r="2" fill="#7dd3fc"/>
                            <circle class="node-core node-3" cx="12" cy="18" r="2.2" fill="#38bdf8"/>
                        </svg>
                    </div>
                    <h1>A Comprehensive Taxonomy of WebAssembly Runtimes with an Empirical Case Study on Performance and Energy in Machine Learning and Arithmetic Workloads</h1>
                </div>
                <div class="hero-subtitle">Interactive artefact demo for cross-runtime WASI-MLarth benchmarking</div>
            </div>
            {"<div class='hero-logo'><img src=\"data:image/png;base64," + logo_base64 + "\" alt=\"HPC NEXUS logo\"></div>" if logo_base64 else ""}
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.header("1) Load data")
    uploaded = st.file_uploader("Upload a CSV to replace the bundled one", type=["csv"])
    st.markdown("The bundled CSV already contains your current benchmark results.")
    st.header("2) Demo controls")
    show_native_reference = st.checkbox("Always compare with native", value=True)
    chart_height = st.slider("Chart height", 240, 520, 340, 20)

try:
    df = load_data(uploaded)
except Exception as e:
    st.error(str(e))
    st.stop()

all_workloads = [w for w in df["workload"].dropna().unique().tolist()]
ml_priority = ["logistic_regression", "naive_bayes", "kmeans", "decision_tree"]

default_index = 0
for ml in ml_priority:
    if ml in all_workloads:
        default_index = all_workloads.index(ml)
        break

workload = st.sidebar.selectbox(
    "Workload",
    all_workloads,
    index=default_index,
    format_func=lambda x: WORKLOAD_LABELS.get(x, x)
)
dataset_size = st.sidebar.selectbox(
    "Dataset Size",
    sorted(df["dataset_size"].dropna().unique().tolist(), key=lambda x: int(str(x).replace("K", ""))),
)
runtime_choices = [r for r in df["runtime"].dropna().unique().tolist()]
default_runtime = "wasmtime_jit" if "wasmtime_jit" in runtime_choices else runtime_choices[0]
runtime = st.sidebar.selectbox("Runtime", runtime_choices, index=runtime_choices.index(default_runtime))
comparison_runtime = st.sidebar.selectbox("Optional second runtime", ["None"] + runtime_choices, index=0)

sub = df[(df["workload"] == workload) & (df["dataset_size"] == dataset_size)].copy()
selected = sub[sub["runtime"] == runtime]
if selected.empty:
    st.warning("No row found for the selected combination.")
    st.stop()
selected_row = selected.iloc[0]
compare = make_compare_table(df, workload, dataset_size)
compare["runtime"] = compare["runtime"].astype(str)

best_time_row = compare.loc[compare["execution_time_s"].idxmin()]
best_energy_row = compare.loc[compare["dynamic_energy_j"].idxmin()]
best_runtime_row = compare.sort_values(["dynamic_energy_j", "execution_time_s"], ascending=[True, True]).iloc[0]
rank_df = compare.sort_values(["execution_time_s", "dynamic_energy_j"]).reset_index(drop=True)
selected_rank = int(rank_df.index[rank_df["runtime"] == runtime][0] + 1)

st.markdown(
    f"""
    <div class="best-award">
        <div class="best-award-title">🏆 The Best Runtime</div>
        <div class="best-award-runtime">{str(best_runtime_row["runtime"]).upper()}</div>
        <div class="best-award-sub">For {WORKLOAD_LABELS.get(workload, workload)} at {dataset_size} • ⏱️ Time: <b>{fmt_num(best_runtime_row["execution_time_s"], 4, " s")}</b> &nbsp;|&nbsp; ⚡ Energy: <b>{fmt_num(best_runtime_row["dynamic_energy_j"], 4, " J")}</b></div>
    </div>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    f"""
    <div class="glass-card">
        <b>Selected scenario:</b> {WORKLOAD_LABELS.get(workload, workload)} • {dataset_size}
        <span class="selected-runtime">{runtime}</span>
        <div style="margin-top:0.45rem; opacity:0.84;">
        Best time: <b>{best_time_row['runtime']}</b> ({fmt_num(best_time_row['execution_time_s'])} s) &nbsp;|&nbsp;
        Best energy: <b>{best_energy_row['runtime']}</b> ({fmt_num(best_energy_row['dynamic_energy_j'])} J) &nbsp;|&nbsp;
        Selected runtime rank by time: <b>#{selected_rank}</b>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

st.markdown("### Visual summary")
c1, c2, c3 = st.columns(3)
with c1:
    metric_tile("Execution Time", fmt_num(selected_row["execution_time_s"], 4, " s"), "Current selected runtime")
with c2:
    metric_tile("Dynamic Energy", fmt_num(selected_row["dynamic_energy_j"], 4, " J"), "Measured dynamic energy")
with c3:
    if workload in ML_WORKLOADS:
        metric_tile("Accuracy", fmt_num(selected_row["accuracy"]), "Model quality stays visible")
    else:
        metric_tile("Benchmark Type", "Arithmetic", "Only time and energy shown")

if workload in ML_WORKLOADS:
    c4, c5, c6 = st.columns(3)
    with c4:
        metric_tile("Precision", fmt_num(selected_row["precision"]), "Positive prediction quality")
    with c5:
        metric_tile("Recall", fmt_num(selected_row["recall"]), "Coverage of positives")
    with c6:
        metric_tile("F1 Score", fmt_num(selected_row["f1_score"]), "Balance of precision/recall")

st.markdown("### Runtime graphs")
base = alt.Chart(compare)

bar_time = base.mark_bar(cornerRadiusTopLeft=6, cornerRadiusTopRight=6).encode(
    x=alt.X("runtime:N", sort=RUNTIME_ORDER, title="Runtime"),
    y=alt.Y("execution_time_s:Q", title="Execution Time (s)"),
    tooltip=["runtime", alt.Tooltip("execution_time_s:Q", format=".4f"), alt.Tooltip("dynamic_energy_j:Q", format=".4f")],
    opacity=alt.condition(alt.datum.runtime == runtime, alt.value(1), alt.value(0.70)),
).properties(height=chart_height)

bar_energy = base.mark_bar(cornerRadiusTopLeft=6, cornerRadiusTopRight=6).encode(
    x=alt.X("runtime:N", sort=RUNTIME_ORDER, title="Runtime"),
    y=alt.Y("dynamic_energy_j:Q", title="Dynamic Energy (J)"),
    tooltip=["runtime", alt.Tooltip("execution_time_s:Q", format=".4f"), alt.Tooltip("dynamic_energy_j:Q", format=".4f")],
    opacity=alt.condition(alt.datum.runtime == runtime, alt.value(1), alt.value(0.70)),
).properties(height=chart_height)

scatter = base.mark_circle(size=180).encode(
    x=alt.X("execution_time_s:Q", title="Execution Time (s)"),
    y=alt.Y("dynamic_energy_j:Q", title="Dynamic Energy (J)"),
    tooltip=["runtime", alt.Tooltip("execution_time_s:Q", format=".4f"), alt.Tooltip("dynamic_energy_j:Q", format=".4f")],
    size=alt.condition(alt.datum.runtime == runtime, alt.value(320), alt.value(130)),
    opacity=alt.condition(alt.datum.runtime == runtime, alt.value(1), alt.value(0.75)),
).properties(height=chart_height + 30)

tab1, tab2, tab3 = st.tabs(["⏱️ Time", "⚡ Energy", "📊 Trade-off"])
with tab1:
    st.altair_chart(bar_time, use_container_width=True)
with tab2:
    st.altair_chart(bar_energy, use_container_width=True)
with tab3:
    st.altair_chart(scatter, use_container_width=True)

if workload in ML_WORKLOADS:
    st.markdown("### ML metric indicators")
    rc1, rc2 = st.columns(2)
    with rc1:
        st.markdown(metric_ring("Accuracy", selected_row["accuracy"], ""), unsafe_allow_html=True)
    with rc2:
        st.markdown(metric_ring("Precision", selected_row["precision"], ""), unsafe_allow_html=True)
    rc3, rc4 = st.columns(2)
    with rc3:
        st.markdown(metric_ring("Recall", selected_row["recall"], ""), unsafe_allow_html=True)
    with rc4:
        st.markdown(metric_ring("F1 Score", selected_row["f1_score"], ""), unsafe_allow_html=True)

st.divider()
st.markdown("### Tables and comparison details")
left, right = st.columns([1.25, 1])

with left:
    st.subheader("Runtime ranking table")
    cols = ["runtime", "execution_time_s", "dynamic_energy_j", "slowdown_vs_native", "energy_overhead_vs_native"]
    if workload in ML_WORKLOADS:
        cols += ["accuracy", "precision", "recall", "f1_score"]
    display = compare[cols].copy()
    st.dataframe(display, use_container_width=True, hide_index=True)

with right:
    st.subheader("Focused comparison")
    comp_rows = [selected_row]
    if comparison_runtime != "None":
        extra = sub[sub["runtime"] == comparison_runtime]
        if not extra.empty:
            comp_rows.append(extra.iloc[0])
    native_row = compare[compare["runtime"] == "native"]
    if show_native_reference and runtime != "native" and not native_row.empty:
        comp_rows.append(native_row.iloc[0])
    comp_df = pd.DataFrame(comp_rows).drop_duplicates(subset=["runtime"])
    show_cols = ["runtime", "execution_time_s", "dynamic_energy_j"]
    if workload in ML_WORKLOADS:
        show_cols += ["accuracy", "precision", "recall", "f1_score"]
    st.dataframe(comp_df[show_cols], use_container_width=True, hide_index=True)

    st.subheader("Presentation summary")
    if workload in ML_WORKLOADS:
        st.success(
            f"For {WORKLOAD_LABELS.get(workload, workload)} at {dataset_size}, {runtime} takes {fmt_num(selected_row['execution_time_s'])} s and {fmt_num(selected_row['dynamic_energy_j'])} J, while keeping Acc={fmt_num(selected_row['accuracy'])}, Prec={fmt_num(selected_row['precision'])}, Rec={fmt_num(selected_row['recall'])}, and F1={fmt_num(selected_row['f1_score'])}."
        )
    else:
        st.success(
            f"For {WORKLOAD_LABELS.get(workload, workload)} at {dataset_size}, {runtime} takes {fmt_num(selected_row['execution_time_s'])} s and {fmt_num(selected_row['dynamic_energy_j'])} J. This focuses the discussion on pure runtime and energy trade-offs."
        )

with st.expander("CSV schema for adding more results"):
    st.code(
        "workload,category,runtime,dataset_size,execution_time_s,dynamic_energy_j,accuracy,precision,recall,f1_score",
        language="text",
    )
    st.markdown(
        """
- `category`: `ml` or `arithmetic`
- `dataset_size`: `100K`, `150K`, `200K`
- For arithmetic workloads, leave `accuracy`, `precision`, `recall`, and `f1_score` empty.
        """
    )

st.markdown('<div class="tiny-footer">Designed and developed by Sallar Khan</div>', unsafe_allow_html=True)
