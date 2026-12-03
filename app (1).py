import streamlit as st
import pandas as pd
import joblib
from pathlib import Path
import html
import plotly.express as px

# ============================================================
# 1. PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="CardioPredict | Heart Health Assessment",
    page_icon="🫀",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "heart_disease_model_expanded.joblib"
FEATURES_PATH = BASE_DIR / "model_features.txt"

FEATURES = [
    "age", "sex", "cp", "trestbps", "chol", "fbs",
    "restecg", "thalach", "exang", "oldpeak", "slope"
]

# ============================================================
# 2. CUSTOM STYLING
# ============================================================

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Manrope:wght@500;600;700;800&display=swap');

    :root {
        --navy: #102033;
        --navy-2: #172d43;
        --teal: #0f9f91;
        --teal-dark: #087f76;
        --ink: #172b3a;
        --muted: #627487;
        --line: #e3ebf1;
        --surface: #ffffff;
        --page: #f4f8fb;
    }

    html, body, [class*="css"] {
        font-family: 'DM Sans', sans-serif;
    }

    .stApp,
    [data-testid="stAppViewContainer"],
    [data-testid="stMain"] {
        background: var(--page);
        color: var(--ink);
    }

    [data-testid="stHeader"] {
        background: rgba(244, 248, 251, 0.92);
    }

    .main .block-container {
        max-width: 1380px;
        padding: 1.8rem 2.2rem 2.4rem;
    }

    h1, h2, h3, h4 {
        font-family: 'Manrope', sans-serif !important;
        color: var(--navy) !important;
        letter-spacing: -0.025em;
    }

    p, li, label, [data-testid="stMarkdownContainer"] {
        color: #35495b;
    }

    /* Sidebar */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #102033 0%, #172d43 100%);
        border-right: 1px solid rgba(255,255,255,.08);
    }

    [data-testid="stSidebar"] * {
        color: #eaf3f8 !important;
    }

    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {
        color: #c4d3df !important;
    }

    [data-testid="stSidebar"] hr {
        border-color: rgba(255,255,255,.16);
    }

    .brand-lockup {
        display: flex;
        align-items: center;
        gap: 12px;
        padding: 5px 0 12px;
    }

    .brand-mark {
        width: 43px;
        height: 43px;
        display: flex;
        align-items: center;
        justify-content: center;
        border-radius: 14px;
        background: linear-gradient(135deg, #17b7a6, #087f76);
        color: white;
        font-size: 23px;
        box-shadow: 0 8px 20px rgba(15,159,145,.25);
    }

    .brand-name {
        font-family: 'Manrope', sans-serif;
        font-weight: 800;
        font-size: 1.1rem;
        color: white;
        line-height: 1.2;
    }

    .brand-caption {
        color: #a9bfce;
        font-size: .72rem;
        margin-top: 3px;
        letter-spacing: .04em;
    }

    /* Hero header */
    .hero {
        position: relative;
        overflow: hidden;
        padding: 34px 38px;
        border-radius: 24px;
        background:
            radial-gradient(circle at 90% 15%, rgba(63, 212, 195, .22), transparent 28%),
            linear-gradient(120deg, #102033 0%, #173c50 58%, #087f76 115%);
        box-shadow: 0 16px 38px rgba(16, 32, 51, .13);
        margin: 4px 0 24px;
    }

    .hero-kicker {
        display: inline-flex;
        align-items: center;
        gap: 8px;
        padding: 6px 11px;
        border: 1px solid rgba(255,255,255,.22);
        border-radius: 999px;
        background: rgba(255,255,255,.08);
        color: #c9f8f1;
        font-size: .75rem;
        font-weight: 700;
        letter-spacing: .08em;
        text-transform: uppercase;
    }

    .hero h1 {
        color: #ffffff !important;
        font-size: clamp(1.9rem, 4vw, 2.7rem) !important;
        line-height: 1.15;
        margin: 17px 0 10px;
    }

    .hero p {
        color: #d6e7ed !important;
        font-size: 1rem;
        line-height: 1.7;
        max-width: 760px;
        margin-bottom: 0;
    }

    .hero-note {
        margin-top: 20px;
        color: #b9d6dd;
        font-size: .78rem;
    }

    /* Small section labels and cards */
    .section-eyebrow {
        color: var(--teal-dark);
        font-size: .72rem;
        font-weight: 800;
        letter-spacing: .12em;
        text-transform: uppercase;
        margin-bottom: 5px;
    }

    .section-subtitle {
        color: var(--muted);
        font-size: .92rem;
        margin-top: -6px;
        margin-bottom: 18px;
    }

    .info-card {
        background: white;
        border: 1px solid var(--line);
        border-radius: 17px;
        padding: 18px 20px;
        box-shadow: 0 5px 18px rgba(16, 32, 51, .035);
        min-height: 105px;
    }

    .info-card-label {
        color: #708294;
        font-size: .75rem;
        font-weight: 700;
        letter-spacing: .06em;
        text-transform: uppercase;
    }

    .info-card-value {
        color: var(--navy);
        font-family: 'Manrope', sans-serif;
        font-size: 1.55rem;
        font-weight: 800;
        margin-top: 7px;
    }

    .info-card-detail {
        color: #7b8d9c;
        font-size: .78rem;
        margin-top: 3px;
    }

    /* Input form */
    .form-intro {
        background: linear-gradient(110deg, #eaf8f6, #f4f9fc);
        border: 1px solid #cfe9e4;
        border-radius: 16px;
        padding: 15px 18px;
        margin: 10px 0 18px;
        color: #315565;
        font-size: .9rem;
        line-height: 1.6;
    }

    .form-section-title {
        display: flex;
        align-items: center;
        gap: 10px;
        color: #142f43;
        font-family: 'Manrope', sans-serif;
        font-size: 1.05rem;
        font-weight: 800;
        margin: 4px 0 3px;
    }

    .form-section-number {
        display: inline-flex;
        width: 29px;
        height: 29px;
        align-items: center;
        justify-content: center;
        border-radius: 9px;
        background: #dff4ef;
        color: #087f76;
        font-size: .8rem;
        font-weight: 800;
    }

    .field-hint {
        color: #718394;
        font-size: .78rem;
        line-height: 1.45;
        margin: -3px 0 10px;
    }

    div[data-testid="stForm"] {
        background: #ffffff;
        border: 1px solid var(--line);
        border-radius: 20px;
        padding: 24px 25px 20px;
        box-shadow: 0 8px 24px rgba(16, 32, 51, .045);
    }

    div[data-testid="stWidgetLabel"] p,
    div[data-testid="stWidgetLabel"] label {
        color: #263e50 !important;
        font-weight: 700 !important;
        font-size: .88rem !important;
    }

    .stNumberInput input,
    .stSelectbox div[data-baseweb="select"] > div {
        background: #fbfdfe !important;
        color: #172b3a !important;
        border: 1px solid #d5e0e8 !important;
        border-radius: 10px !important;
        min-height: 44px;
    }

    [data-baseweb="menu"] {
        background: white !important;
    }

    [data-baseweb="menu"] * {
        color: #172b3a !important;
    }

    .stNumberInput button {
        color: #263e50 !important;
        background: #edf3f6 !important;
    }

    .stButton button,
    .stFormSubmitButton button,
    .stDownloadButton button {
        border-radius: 11px !important;
        min-height: 46px;
        font-weight: 750 !important;
        border: 0 !important;
        transition: transform .15s ease, box-shadow .15s ease;
    }

    .stFormSubmitButton button[kind="primary"] {
        background: linear-gradient(100deg, #0f9f91, #087f76) !important;
        color: white !important;
        box-shadow: 0 7px 16px rgba(15,159,145,.2);
    }

    .stFormSubmitButton button:hover,
    .stDownloadButton button:hover {
        transform: translateY(-1px);
        box-shadow: 0 8px 18px rgba(16,32,51,.12);
    }

    [data-testid="stMetric"] {
        background: white;
        border: 1px solid var(--line);
        border-radius: 15px;
        padding: 17px 18px;
        box-shadow: 0 5px 18px rgba(16,32,51,.035);
    }

    [data-testid="stMetricLabel"] {
        color: #6c7f90 !important;
        font-weight: 700 !important;
    }

    [data-testid="stMetricValue"] {
        color: var(--navy) !important;
        font-family: 'Manrope', sans-serif;
        font-weight: 800 !important;
    }

    [data-testid="stAlert"] {
        border-radius: 13px;
    }

    .result-panel {
        border-radius: 18px;
        padding: 22px 24px;
        border: 1px solid;
        margin: 8px 0 18px;
    }

    .result-positive {
        background: #fff7f4;
        border-color: #f4c7b9;
    }

    .result-negative {
        background: #effaf7;
        border-color: #b9e7d9;
    }

    .result-title {
        font-family: 'Manrope', sans-serif;
        font-size: 1.22rem;
        font-weight: 800;
        margin-bottom: 5px;
    }

    .result-copy {
        font-size: .9rem;
        line-height: 1.6;
        color: #526577;
    }

    /* Footer */
    .app-footer {
        margin-top: 48px;
        padding: 25px 10px 8px;
        border-top: 1px solid #dce6ed;
        text-align: center;
    }

    .footer-brand {
        color: #183449;
        font-family: 'Manrope', sans-serif;
        font-size: 1rem;
        font-weight: 800;
    }

    .footer-copy {
        color: #718394;
        font-size: .79rem;
        line-height: 1.8;
        margin-top: 7px;
    }

    .footer-disclaimer {
        display: inline-block;
        margin-top: 10px;
        padding: 7px 12px;
        border-radius: 999px;
        background: #eaf1f5;
        color: #526777;
        font-size: .72rem;
        font-weight: 600;
    }

    @media (max-width: 768px) {
        .main .block-container {
            padding: 1rem .9rem 1.5rem;
        }
        .hero {
            padding: 25px 22px;
            border-radius: 18px;
        }
        div[data-testid="stForm"] {
            padding: 17px 14px;
        }
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ============================================================
# 3. LOAD MODEL AND VALIDATE EXPECTED FEATURES
# ============================================================

@st.cache_resource
def load_model(model_path: str):
    return joblib.load(model_path)


if not MODEL_PATH.exists():
    st.error(
        f"Model file not found: {MODEL_PATH.name}. "
        "Place heart_disease_model_expanded.joblib in the same folder as app.py."
    )
    st.stop()

try:
    model = load_model(str(MODEL_PATH))
except Exception as error:
    st.error("The trained model could not be loaded.")
    st.exception(error)
    st.stop()

if FEATURES_PATH.exists():
    saved_features = [
        line.strip()
        for line in FEATURES_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
else:
    saved_features = FEATURES.copy()

if saved_features != FEATURES:
    st.error(
        "The feature list in model_features.txt does not match the form configured "
        "in this app. Please check the file before making predictions."
    )
    st.write("Features expected by this app:", FEATURES)
    st.write("Features found in model_features.txt:", saved_features)
    st.stop()

# Verify the actual serialized pipeline expects the same feature order.
model_features = getattr(model, "feature_names_in_", None)
if model_features is not None and list(model_features) != FEATURES:
    st.error("The loaded model does not match the 11-feature form in this app.")
    st.write("Model expects:", list(model_features))
    st.write("App provides:", FEATURES)
    st.stop()

# ============================================================
# 4. SIDEBAR
# ============================================================

with st.sidebar:
    st.markdown(
        """
        <div class="brand-lockup">
            <div class="brand-mark">🫀</div>
            <div>
                <div class="brand-name">CardioPredict</div>
                <div class="brand-caption">HEART HEALTH • ML PROJECT</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.divider()
    st.markdown("### About the project")
    st.write(
        "An educational machine-learning application that demonstrates "
        "classification using selected heart-health dataset features."
    )

    st.divider()
    st.markdown("### Model information")
    st.write("**Algorithm:** Logistic Regression")
    st.write("**Pipeline:** Preprocessing + classifier")
    st.write(f"**Input features:** {len(FEATURES)}")
    st.caption(f"Model file: {MODEL_PATH.name}")

    st.divider()
    st.markdown("### Technology")
    st.write("Python · Pandas · Scikit-learn · Joblib · Streamlit")

    st.divider()
    st.info(
        "This is an educational demonstration. It is not a medical device "
        "and must not be used to diagnose, rule out, or treat a condition."
    )

# ============================================================
# 5. HEADER
# ============================================================

st.markdown(
    """
    <div class="hero">
        <div class="hero-kicker">✦ Machine-learning demonstration</div>
        <h1>Heart Health Assessment</h1>
        <p>
            Explore how a trained classification model processes selected
            cardiovascular dataset measurements and produces an educational
            model output.
        </p>
        <div class="hero-note">11 model input features &nbsp; • &nbsp; Saved Scikit-learn pipeline</div>
    </div>
    """,
    unsafe_allow_html=True,
)

# Compact overview cards
overview_cols = st.columns(3)
overview = [
    ("MODEL", "Logistic Regression", "Saved preprocessing pipeline"),
    ("INPUTS", "11 features", "Aligned with the trained model"),
    ("OUTPUT", "Two classes", "Dataset labels: 0 and 1"),
]
for col, (label, value, detail) in zip(overview_cols, overview):
    with col:
        st.markdown(
            f"""
            <div class="info-card">
                <div class="info-card-label">{html.escape(label)}</div>
                <div class="info-card-value" style="font-size:1.25rem">{html.escape(value)}</div>
                <div class="info-card-detail">{html.escape(detail)}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

st.write("")
st.warning(
    "Important: This application is for educational use only. Its output is "
    "not a diagnosis, a clinical risk estimate, or a substitute for a qualified "
    "healthcare professional."
)

# ============================================================
# 6. PROJECT ANALYTICS: DATASET CHARTS + VISUALS
# ============================================================

DATA_PATH = BASE_DIR / "heart_cleaned_920.csv"
MODEL_COMPARISON_PATH = BASE_DIR / "hospital_validation_summary.csv"
HOSPITAL_RESULTS_PATH = BASE_DIR / "hospital_validation_results.csv"

st.markdown('<div class="section-eyebrow">Explore the data</div>', unsafe_allow_html=True)
st.header("Project analytics & visual insights")
st.markdown(
    '<div class="section-subtitle">Explore the dataset and model-validation results used in this project. '
    'Charts appear when the matching CSV files are present in the project folder.</div>',
    unsafe_allow_html=True,
)

# An original lightweight SVG illustration keeps the app self-contained; no external image URL is required.
heart_visual = """
<div style="background:linear-gradient(135deg,#102033,#0b756f);border-radius:20px;padding:20px 22px;color:white;min-height:230px;display:flex;align-items:center;gap:22px;">
  <div style="flex:1;min-width:0;">
    <div style="font-size:11px;letter-spacing:2px;font-weight:800;color:#9de8dc;text-transform:uppercase;">Cardiovascular overview</div>
    <div style="font-family:Manrope,sans-serif;font-size:23px;font-weight:800;line-height:1.2;margin:9px 0;">The heart & its rhythm</div>
    <div style="font-size:13px;line-height:1.6;color:#d4e8e9;">A simple visual motif for the project. The model uses structured dataset measurements, not medical images or scans.</div>
    <div style="font-size:11px;color:#9de8dc;margin-top:13px;">ILLUSTRATIVE GRAPHIC · NOT AN ANATOMICAL REFERENCE</div>
  </div>
  <div style="width:42%;max-width:220px;">
    <svg viewBox="0 0 240 210" role="img" aria-label="Stylized heart and heartbeat illustration" style="width:100%;height:auto;">
      <defs><linearGradient id="heartGrad" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#ff8c87"/><stop offset="1" stop-color="#e84862"/></linearGradient></defs>
      <path d="M118 55 C94 18 42 35 43 82 C44 123 91 159 120 183 C151 157 198 122 198 82 C198 35 146 18 118 55Z" fill="url(#heartGrad)" stroke="#ffd2cc" stroke-width="3"/>
      <path d="M111 50 C105 22 110 12 125 10 M140 51 C146 23 160 20 171 30" fill="none" stroke="#ffb5ad" stroke-width="10" stroke-linecap="round"/>
      <path d="M10 108 H58 L76 86 L94 128 L111 96 L126 108 H230" fill="none" stroke="#b9fff1" stroke-width="4" stroke-linecap="round" stroke-linejoin="round"/>
      <circle cx="120" cy="108" r="5" fill="#fff"/>
    </svg>
  </div>
</div>
"""
st.markdown(heart_visual, unsafe_allow_html=True)
st.write("")

@st.cache_data

def load_optional_csv(path_string: str):
    path = Path(path_string)
    if path.exists():
        return pd.read_csv(path)
    return None

analytics_tabs = st.tabs(["Dataset overview", "Feature relationships", "Model performance", "Hospital validation"])

with analytics_tabs[0]:
    dataset = load_optional_csv(str(DATA_PATH))
    if dataset is None:
        st.info("To display dataset charts, place **heart_cleaned_920.csv** beside app.py.")
    else:
        if "target" not in dataset.columns:
            st.warning("The dataset file does not contain a target column, so these charts cannot be displayed.")
        else:
            a, b, c = st.columns(3)
            a.metric("Dataset records", f"{len(dataset):,}")
            b.metric("Input features", str(len(FEATURES)))
            c.metric("Source hospitals", str(dataset["dataset_source"].nunique()) if "dataset_source" in dataset else "Not available")

            chart_left, chart_right = st.columns(2)
            with chart_left:
                target_counts = dataset["target"].value_counts().sort_index().rename(index={0: "Class 0", 1: "Class 1"}).reset_index()
                target_counts.columns = ["Dataset label", "Records"]
                fig_target = px.pie(target_counts, names="Dataset label", values="Records", hole=0.58,
                                    title="Target class distribution", color_discrete_sequence=["#0f9f91", "#f08a72"])
                fig_target.update_layout(legend_title_text="", margin=dict(t=55,b=15,l=10,r=10), height=340)
                st.plotly_chart(fig_target, use_container_width=True)
            with chart_right:
                if "dataset_source" in dataset.columns:
                    source_counts = dataset["dataset_source"].value_counts().rename_axis("Hospital dataset").reset_index(name="Records")
                    fig_sources = px.bar(source_counts, x="Hospital dataset", y="Records", color="Hospital dataset",
                                         title="Records contributed by source", text="Records",
                                         color_discrete_sequence=px.colors.qualitative.Set2)
                    fig_sources.update_layout(showlegend=False, margin=dict(t=55,b=15,l=10,r=10), height=340, xaxis_title="", yaxis_title="Records")
                    st.plotly_chart(fig_sources, use_container_width=True)
                else:
                    st.info("No dataset_source column found for source comparison.")

            if "age" in dataset.columns:
                fig_age = px.histogram(dataset, x="age", color=dataset["target"].map({0:"Class 0",1:"Class 1"}),
                                       nbins=22, barmode="overlay", opacity=0.78,
                                       title="Age distribution by dataset class",
                                       labels={"color":"Dataset label", "age":"Age (years)"},
                                       color_discrete_sequence=["#0f9f91", "#f08a72"])
                fig_age.update_layout(margin=dict(t=55,b=15,l=10,r=10), height=360)
                st.plotly_chart(fig_age, use_container_width=True)

with analytics_tabs[1]:
    dataset = load_optional_csv(str(DATA_PATH))
    if dataset is None:
        st.info("Add **heart_cleaned_920.csv** to view feature relationship charts.")
    else:
        chart_cols = [c for c in ["age", "trestbps", "chol", "thalach", "oldpeak", "target"] if c in dataset.columns]
        if len(chart_cols) >= 3:
            corr = dataset[chart_cols].corr(numeric_only=True)
            fig_corr = px.imshow(corr, text_auto=".2f", aspect="auto", color_continuous_scale="RdBu_r",
                                 zmin=-1, zmax=1, title="Correlation heatmap of selected numeric features")
            fig_corr.update_layout(margin=dict(t=60,b=20,l=10,r=10), height=500)
            st.plotly_chart(fig_corr, use_container_width=True)
        if all(c in dataset.columns for c in ["age", "thalach", "target"]):
            plot_data = dataset.dropna(subset=["age", "thalach", "target"]).copy()
            plot_data["Dataset label"] = plot_data["target"].map({0:"Class 0",1:"Class 1"}).fillna(plot_data["target"].astype(str))
            fig_scatter = px.scatter(plot_data, x="age", y="thalach", color="Dataset label",
                                     title="Age vs maximum heart rate in the dataset",
                                     labels={"age":"Age (years)", "thalach":"Maximum heart rate"},
                                     opacity=0.72, color_discrete_sequence=["#0f9f91", "#f08a72"])
            fig_scatter.update_layout(margin=dict(t=55,b=15,l=10,r=10), height=390)
            st.plotly_chart(fig_scatter, use_container_width=True)
        st.caption("These are descriptive patterns in the historical dataset. Correlation does not establish causation or clinical significance.")

with analytics_tabs[2]:
    model_results = load_optional_csv(str(MODEL_COMPARISON_PATH))
    if model_results is None:
        st.info("Add **hospital_validation_summary.csv** to view cross-hospital model comparison charts.")
    else:
        required_metrics = ["Accuracy", "Precision", "Recall", "F1 Score", "ROC AUC"]
        available_metrics = [metric for metric in required_metrics if metric in model_results.columns]
        if "Model" in model_results.columns and available_metrics:
            selected_metric = st.selectbox("Choose evaluation metric", available_metrics, key="analytics_model_metric")
            fig_models = px.bar(model_results, x="Model", y=selected_metric, color="Model", text_auto=".3f",
                                title=f"Average leave-one-hospital-out {selected_metric}",
                                range_y=[0,1], color_discrete_sequence=px.colors.qualitative.Set2)
            fig_models.update_layout(showlegend=False, yaxis_title=selected_metric, xaxis_title="", margin=dict(t=55,b=15,l=10,r=10), height=390)
            st.plotly_chart(fig_models, use_container_width=True)
            st.dataframe(model_results, use_container_width=True, hide_index=True)
            st.caption("These values summarize leave-one-hospital-out validation. They are not a fully external clinical validation study.")
        else:
            st.warning("The model summary CSV does not contain the expected columns.")

with analytics_tabs[3]:
    hospital_results = load_optional_csv(str(HOSPITAL_RESULTS_PATH))
    if hospital_results is None:
        st.info("Add **hospital_validation_results.csv** to compare results across the four source datasets.")
    elif all(c in hospital_results.columns for c in ["Hospital", "Model", "Accuracy"]):
        fig_hosp = px.bar(hospital_results, x="Hospital", y="Accuracy", color="Model", barmode="group",
                          title="Accuracy by hospital dataset and model", range_y=[0,1],
                          color_discrete_sequence=px.colors.qualitative.Set2)
        fig_hosp.update_layout(margin=dict(t=55,b=15,l=10,r=10), height=420, yaxis_title="Accuracy", xaxis_title="")
        st.plotly_chart(fig_hosp, use_container_width=True)
        hospital_metric = st.selectbox("Hospital metric", ["Accuracy", "Precision", "Recall", "F1 Score", "ROC AUC"], key="hospital_metric_select")
        if hospital_metric in hospital_results.columns:
            heat = hospital_results.pivot(index="Hospital", columns="Model", values=hospital_metric)
            fig_heat = px.imshow(heat, text_auto=".3f", aspect="auto", color_continuous_scale="Teal",
                                 title=f"{hospital_metric} comparison heatmap", zmin=0, zmax=1)
            fig_heat.update_layout(margin=dict(t=55,b=15,l=10,r=10), height=360)
            st.plotly_chart(fig_heat, use_container_width=True)
    else:
        st.warning("The hospital validation CSV does not contain the expected columns.")

st.caption("Charts are for project exploration and model evaluation only; they are not medical advice or patient-level risk graphics.")
st.divider()

# ============================================================
# 7. INPUT FORM
# ============================================================

st.markdown('<div class="section-eyebrow">Assessment workspace</div>', unsafe_allow_html=True)
st.header("Build an assessment profile")
st.markdown(
    '<div class="section-subtitle">Complete the fields below using the measurements and category definitions. '
    'All 11 inputs match the saved model in the exact expected order.</div>',
    unsafe_allow_html=True,
)
st.markdown(
    """
    <div class="form-intro">
      <strong>Before you begin:</strong> Use values from a dataset record or a properly
      measured source. Do not guess clinical measurements. The category descriptions
      below explain the dataset codes; they are not medical advice.
    </div>
    """,
    unsafe_allow_html=True,
)

with st.form("heart_prediction_form", clear_on_submit=False):
    # Section 1 — demographic
    st.markdown(
        '<div class="form-section-title"><span class="form-section-number">01</span> '
        'Demographic details</div><div class="field-hint">Basic record information used by the model.</div>',
        unsafe_allow_html=True,
    )
    col1, col2 = st.columns(2)
    with col1:
        age = st.number_input(
            "Age",
            min_value=1, max_value=120, value=50, step=1,
            help="Age in completed years.",
        )
    with col2:
        sex = st.selectbox(
            "Sex recorded in dataset",
            [0, 1],
            format_func=lambda x: "Female · code 0" if x == 0 else "Male · code 1",
            help="This is the dataset's binary coding, not a broader description of sex or gender.",
        )

    st.divider()

    # Section 2 — clinical measurements
    st.markdown(
        '<div class="form-section-title"><span class="form-section-number">02</span> '
        'Clinical measurements</div><div class="field-hint">Enter the recorded resting measurements and blood-test values.</div>',
        unsafe_allow_html=True,
    )
    col1, col2, col3 = st.columns(3)
    with col1:
        trestbps = st.number_input(
            "Resting blood pressure",
            min_value=50.0, max_value=250.0, value=120.0, step=1.0,
            help="Resting systolic blood pressure in mm Hg, as represented in the dataset.",
        )
        st.caption("Unit: mm Hg")
    with col2:
        chol = st.number_input(
            "Serum cholesterol",
            min_value=50.0, max_value=700.0, value=200.0, step=1.0,
            help="Serum cholesterol measurement in mg/dl.",
        )
        st.caption("Unit: mg/dl")
    with col3:
        fbs = st.selectbox(
            "Fasting blood sugar above 120 mg/dl?",
            [0, 1],
            format_func=lambda x: "No · code 0" if x == 0 else "Yes · code 1",
            help="Dataset flag: 1 means fasting blood sugar is greater than 120 mg/dl.",
        )

    st.markdown("##### Resting ECG & chest-pain categories")
    col1, col2 = st.columns(2)
    with col1:
        cp_labels = {
            1: "Typical angina · code 1",
            2: "Atypical angina · code 2",
            3: "Non-anginal pain · code 3",
            4: "Asymptomatic · code 4",
        }
        cp = st.selectbox(
            "Chest pain type",
            [1, 2, 3, 4],
            format_func=lambda x: cp_labels[x],
            help="Choose the description that matches the source dataset category.",
        )
    with col2:
        restecg_labels = {
            0: "Normal · code 0",
            1: "ST-T wave abnormality · code 1",
            2: "Left ventricular hypertrophy · code 2",
        }
        restecg = st.selectbox(
            "Resting electrocardiographic result",
            [0, 1, 2],
            format_func=lambda x: restecg_labels[x],
            help="Select the recorded resting ECG category. Do not infer this from symptoms.",
        )

    st.divider()

    # Section 3 — exercise-related values
    st.markdown(
        '<div class="form-section-title"><span class="form-section-number">03</span> '
        'Exercise & cardiac measurements</div><div class="field-hint">Values recorded during or after an exercise test.</div>',
        unsafe_allow_html=True,
    )
    col1, col2 = st.columns(2)
    with col1:
        thalach = st.number_input(
            "Maximum heart rate achieved",
            min_value=50.0, max_value=250.0, value=150.0, step=1.0,
            help="Maximum heart rate achieved during the recorded exercise test.",
        )
        st.caption("Unit: beats per minute (bpm)")
    with col2:
        exang = st.selectbox(
            "Exercise-induced angina",
            [0, 1],
            format_func=lambda x: "No · code 0" if x == 0 else "Yes · code 1",
            help="Whether exercise-induced angina was recorded.",
        )

    col1, col2 = st.columns(2)
    with col1:
        oldpeak = st.number_input(
            "ST depression (oldpeak)",
            min_value=0.0, max_value=10.0, value=1.0, step=0.1,
            help="ST depression induced by exercise relative to rest, as recorded in the dataset.",
        )
    with col2:
        slope_labels = {
            1: "Upsloping · code 1",
            2: "Flat · code 2",
            3: "Downsloping · code 3",
        }
        slope = st.selectbox(
            "Slope of peak-exercise ST segment",
            [1, 2, 3],
            format_func=lambda x: slope_labels[x],
            help="Choose the category recorded in the source dataset.",
        )

    st.divider()
    st.caption(
        "Privacy note: this form does not ask for a name, email address, or patient ID. "
        "Values are passed to the local prediction pipeline when you submit."
    )

    submitted = st.form_submit_button(
        "Run assessment  →",
        type="primary",
        use_container_width=True,
    )

# ============================================================
# 8. PREDICTION RESULTS
# ============================================================

if submitted:
    input_values = {
        "age": age,
        "sex": sex,
        "cp": cp,
        "trestbps": trestbps,
        "chol": chol,
        "fbs": fbs,
        "restecg": restecg,
        "thalach": thalach,
        "exang": exang,
        "oldpeak": oldpeak,
        "slope": slope,
    }

    input_data = pd.DataFrame([input_values], columns=FEATURES)

    try:
        prediction = int(model.predict(input_data)[0])

        if hasattr(model, "predict_proba"):
            probabilities = model.predict_proba(input_data)[0]
            classes = list(model.classes_)
            probability_by_class = {
                int(class_label): float(probability)
                for class_label, probability in zip(classes, probabilities)
            }
            class_0_score = probability_by_class.get(0, 0.0) * 100
            class_1_score = probability_by_class.get(1, 0.0) * 100
            predicted_score = probability_by_class.get(prediction, 0.0) * 100
        else:
            class_0_score = None
            class_1_score = None
            predicted_score = None

        st.divider()
        st.markdown('<div class="section-eyebrow">Model output</div>', unsafe_allow_html=True)
        st.header("Assessment results")

        if prediction == 1:
            st.markdown(
                """
                <div class="result-panel result-positive">
                    <div class="result-title" style="color:#a33e2b">
                        Model classified this record as class 1
                    </div>
                    <div class="result-copy">
                        In this dataset, class 1 represents the disease-present label.
                        This is a model classification only and does not establish
                        whether a person has heart disease.
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        elif prediction == 0:
            st.markdown(
                """
                <div class="result-panel result-negative">
                    <div class="result-title" style="color:#087f65">
                        Model classified this record as class 0
                    </div>
                    <div class="result-copy">
                        In this dataset, class 0 represents the no-disease label.
                        This output cannot rule out heart disease or replace
                        clinical assessment.
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.info(f"The model returned class {prediction}. Check the target label mapping.")

        metric_cols = st.columns(3)
        with metric_cols[0]:
            st.metric("Predicted dataset class", f"Class {prediction}")
        with metric_cols[1]:
            st.metric(
                "Class 0 · No-disease label",
                f"{class_0_score:.1f}%" if class_0_score is not None else "Unavailable",
            )
        with metric_cols[2]:
            st.metric(
                "Class 1 · Disease-present label",
                f"{class_1_score:.1f}%" if class_1_score is not None else "Unavailable",
            )

        if class_0_score is not None and class_1_score is not None:
            st.markdown("### Prediction visualisation")
            st.markdown(
                '<div class="section-subtitle">A larger view of the two class scores returned by the model.</div>',
                unsafe_allow_html=True,
            )

            import plotly.graph_objects as go

            chart_col, gauge_col = st.columns([1.65, 1], gap="large")
            with chart_col:
                score_plot = pd.DataFrame({
                    "Dataset class": [
                        "Class 0 · No-disease label",
                        "Class 1 · Disease-present label",
                    ],
                    "Model score": [class_0_score, class_1_score],
                })
                fig_scores = px.bar(
                    score_plot,
                    x="Model score",
                    y="Dataset class",
                    orientation="h",
                    text=score_plot["Model score"].map(lambda value: f"{value:.1f}%"),
                    color="Dataset class",
                    color_discrete_map={
                        "Class 0 · No-disease label": "#0f9f91",
                        "Class 1 · Disease-present label": "#e47768",
                    },
                    range_x=[0, 100],
                    title="Model score by dataset class",
                )
                fig_scores.update_traces(
                    textposition="outside",
                    cliponaxis=False,
                    marker_line_width=0,
                    width=0.55,
                )
                fig_scores.update_layout(
                    height=365,
                    showlegend=False,
                    xaxis_title="Model score (%)",
                    yaxis_title="",
                    margin=dict(t=65, b=35, l=12, r=45),
                    plot_bgcolor="white",
                    paper_bgcolor="white",
                    font=dict(family="DM Sans, sans-serif", color="#263e50", size=13),
                    title=dict(font=dict(size=18, color="#102033")),
                    xaxis=dict(range=[0, 108], ticksuffix="%", gridcolor="#e8eef2"),
                    yaxis=dict(autorange="reversed", showgrid=False),
                )
                st.plotly_chart(fig_scores, use_container_width=True)

            with gauge_col:
                fig_gauge = go.Figure(go.Indicator(
                    mode="gauge+number",
                    value=predicted_score if predicted_score is not None else 0,
                    number={"suffix": "%", "font": {"size": 38, "color": "#102033"}},
                    title={"text": "Score for predicted class", "font": {"size": 15, "color": "#526577"}},
                    gauge={
                        "axis": {"range": [0, 100], "ticksuffix": "%", "tickwidth": 1, "tickcolor": "#9aabb7"},
                        "bar": {"color": "#0f9f91" if prediction == 0 else "#e47768", "thickness": 0.28},
                        "bgcolor": "#f4f8fb",
                        "borderwidth": 0,
                        "steps": [
                            {"range": [0, 50], "color": "#edf2f5"},
                            {"range": [50, 100], "color": "#e4edf1"},
                        ],
                    },
                ))
                fig_gauge.update_layout(
                    height=365,
                    margin=dict(t=75, b=25, l=22, r=22),
                    paper_bgcolor="white",
                    font=dict(family="DM Sans, sans-serif"),
                )
                st.plotly_chart(fig_gauge, use_container_width=True)

            st.info(
                "Interpretation: these percentages are the model's predict_proba scores "
                "for the two dataset labels. They are not clinically validated probabilities, "
                "a personal risk estimate, or a diagnosis."
            )

        with st.expander("View submitted feature values"):
            st.dataframe(input_data, use_container_width=True, hide_index=True)

        report = input_data.copy()
        report["predicted_class"] = prediction
        if class_0_score is not None:
            report["class_0_model_score_percent"] = round(class_0_score, 2)
            report["class_1_model_score_percent"] = round(class_1_score, 2)

        st.download_button(
            "Download assessment report (CSV)",
            data=report.to_csv(index=False).encode("utf-8"),
            file_name="heart_disease_model_output.csv",
            mime="text/csv",
            use_container_width=True,
        )

    except Exception as error:
        st.error("The model could not generate an output for these inputs.")
        st.exception(error)

# ============================================================
# 9. FOOTER
# ============================================================

st.markdown(
    """
    <div class="app-footer">
        <div class="footer-brand">🫀 CardioPredict</div>
        <div class="footer-copy">
            CodeAlpha Machine Learning Internship Project<br>
            Built with Python · Pandas · Scikit-learn · Streamlit<br>
            Demonstrating a saved machine-learning classification pipeline
        </div>
        <div class="footer-disclaimer">
            Educational use only · Not a medical diagnosis or treatment tool
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)
