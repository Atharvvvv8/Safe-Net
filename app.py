
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import joblib
import json
from pathlib import Path
from datetime import datetime
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report, confusion_matrix

# ============================================================
# SAFENET AI - NETWORK ANOMALY DETECTION DASHBOARD
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

MODEL_DIR = BASE_DIR / "models" / "audited"
DATA_DIR = BASE_DIR / "data" / "processed" / "audited"
REPORT_DIR = BASE_DIR / "reports" / "audited"

BINARY_MODEL_PATH = MODEL_DIR / "best_binary_model.joblib"
MULTICLASS_MODEL_PATH = MODEL_DIR / "best_multiclass_model.joblib"

BINARY_FEATURE_PATH = DATA_DIR / "X_train_binary.csv"
MULTICLASS_FEATURE_PATH = DATA_DIR / "X_train_multiclass.csv"

BINARY_TEST_PATH = DATA_DIR / "y_test_binary.csv"
MULTICLASS_TEST_PATH = DATA_DIR / "y_test_multiclass.csv"

BINARY_COMPARISON_PATH = REPORT_DIR / "binary_model_comparison.csv"
MULTICLASS_COMPARISON_PATH = REPORT_DIR / "multiclass_model_comparison.csv"

# Validation outputs are saved directly inside the main reports folder.
VALIDATION_DIR = BASE_DIR / "reports"

BINARY_VALIDATION_REPORT_PATH = VALIDATION_DIR / "binary_validation_report.csv"
BINARY_VALIDATION_MATRIX_PATH = VALIDATION_DIR / "binary_validation_confusion_matrix.csv"
BINARY_VALIDATION_PREDICTIONS_PATH = VALIDATION_DIR / "binary_validation_predictions.csv"

MULTICLASS_VALIDATION_REPORT_PATH = VALIDATION_DIR / "multiclass_validation_report.csv"
MULTICLASS_VALIDATION_MATRIX_PATH = VALIDATION_DIR / "multiclass_validation_confusion_matrix.csv"
MULTICLASS_VALIDATION_PREDICTIONS_PATH = VALIDATION_DIR / "multiclass_validation_predictions.csv"


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="SafeNet AI | Security Intelligence",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ============================================================
# CUSTOM CSS
# ============================================================

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=DM+Mono:wght@400;500&family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background:
        radial-gradient(ellipse at 10% 0%, rgba(0, 190, 255, 0.08), transparent 35%),
        radial-gradient(ellipse at 90% 10%, rgba(0, 110, 255, 0.07), transparent 30%),
        #070b14;
    color: #e8f0ff;
}

[data-testid="stHeader"] {
    background: rgba(7, 11, 20, 0.85);
}

[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0b1424, #080d18);
    border-right: 1px solid rgba(0, 190, 255, 0.15);
}

[data-testid="stSidebar"] * {
    color: #dceaff;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1500px;
}

h1, h2, h3 {
    color: #f0f6ff !important;
    letter-spacing: -0.7px;
}

p, label {
    color: #a9bad0;
}

.metric-card {
    background: linear-gradient(145deg, rgba(17, 31, 52, 0.95), rgba(10, 18, 32, 0.95));
    border: 1px solid rgba(0, 190, 255, 0.17);
    border-radius: 16px;
    padding: 21px;
    min-height: 130px;
    box-shadow: 0 8px 30px rgba(0,0,0,0.18);
    transition: all 0.25s ease;
    animation: fadeUp 0.65s ease both;
}

.metric-card:hover {
    transform: translateY(-4px);
    border-color: rgba(0, 210, 255, 0.55);
    box-shadow: 0 12px 35px rgba(0, 170, 255, 0.10);
}

.metric-label {
    font-size: 12px;
    color: #8ea6c2;
    text-transform: uppercase;
    letter-spacing: 1.3px;
    font-weight: 600;
}

.metric-value {
    font-size: 29px;
    color: #f3f8ff;
    font-weight: 800;
    margin-top: 12px;
}

.metric-note {
    font-size: 11px;
    color: #00c8ff;
    margin-top: 5px;
}

.hero {
    background: linear-gradient(110deg, rgba(10, 29, 52, 0.96), rgba(9, 17, 32, 0.96));
    border: 1px solid rgba(0, 190, 255, 0.22);
    border-radius: 20px;
    padding: 30px;
    margin-bottom: 25px;
    position: relative;
    overflow: hidden;
    animation: fadeUp 0.7s ease both;
}

.hero:after {
    content: "";
    position: absolute;
    width: 260px;
    height: 260px;
    right: -90px;
    top: -110px;
    border-radius: 50%;
    background: rgba(0, 180, 255, 0.09);
    filter: blur(5px);
}

.hero-tag {
    color: #00cfff;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 2px;
}

.hero-title {
    font-size: 35px;
    font-weight: 800;
    color: #f4f8ff;
    margin-top: 8px;
}

.hero-subtitle {
    color: #9eb2cc;
    font-size: 14px;
    margin-top: 8px;
}

.section-label {
    color: #00c8ff;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 1.8px;
    margin-bottom: 8px;
}

.panel {
    background: rgba(13, 24, 42, 0.8);
    border: 1px solid rgba(100, 160, 210, 0.13);
    border-radius: 16px;
    padding: 20px;
}

.status-pill {
    display: inline-block;
    background: rgba(0, 210, 150, 0.10);
    border: 1px solid rgba(0, 210, 150, 0.3);
    color: #39e6ae;
    border-radius: 30px;
    padding: 6px 12px;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 0.5px;
}

div[data-testid="stButton"] button {
    background: linear-gradient(100deg, #007ebd, #00b9d9);
    color: white;
    border: none;
    border-radius: 10px;
    font-weight: 700;
    min-height: 43px;
    transition: all 0.2s ease;
}

div[data-testid="stButton"] button:hover {
    transform: translateY(-2px);
    box-shadow: 0 6px 20px rgba(0, 190, 255, 0.25);
    color: white;
}

div[data-testid="stFileUploader"] {
    background: rgba(12, 25, 44, 0.7);
    border: 1px dashed rgba(0, 190, 255, 0.35);
    border-radius: 14px;
    padding: 15px;
}

div[data-testid="stDataFrame"] {
    border: 1px solid rgba(0, 190, 255, 0.15);
    border-radius: 12px;
}

.stTabs [data-baseweb="tab"] {
    color: #9eb2cc;
    font-weight: 600;
}

.stTabs [aria-selected="true"] {
    color: #00c8ff !important;
}

hr {
    border-color: rgba(100, 160, 210, 0.15);
}

@keyframes fadeUp {
    from {
        opacity: 0;
        transform: translateY(12px);
    }
    to {
        opacity: 1;
        transform: translateY(0);
    }
}

</style>
""", unsafe_allow_html=True)


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def check_required_files():
    required = [
        BINARY_MODEL_PATH,
        MULTICLASS_MODEL_PATH,
        BINARY_FEATURE_PATH,
        MULTICLASS_FEATURE_PATH,
        BINARY_TEST_PATH,
        MULTICLASS_TEST_PATH,
        BINARY_COMPARISON_PATH,
        MULTICLASS_COMPARISON_PATH,
        BINARY_VALIDATION_REPORT_PATH,
        BINARY_VALIDATION_MATRIX_PATH,
        BINARY_VALIDATION_PREDICTIONS_PATH,
        MULTICLASS_VALIDATION_REPORT_PATH,
        MULTICLASS_VALIDATION_MATRIX_PATH,
        MULTICLASS_VALIDATION_PREDICTIONS_PATH
    ]

    missing = [str(path) for path in required if not path.exists()]
    return missing


@st.cache_resource(show_spinner="Loading trained AI models...")
def load_models():
    binary_model = joblib.load(BINARY_MODEL_PATH)
    multiclass_model = joblib.load(MULTICLASS_MODEL_PATH)
    return binary_model, multiclass_model


@st.cache_data(show_spinner=False)
def load_feature_columns():
    binary_columns = pd.read_csv(BINARY_FEATURE_PATH, nrows=1).columns.tolist()
    multiclass_columns = pd.read_csv(MULTICLASS_FEATURE_PATH, nrows=1).columns.tolist()
    return binary_columns, multiclass_columns


@st.cache_data(show_spinner=False)
def load_test_labels():
    binary_y = pd.read_csv(BINARY_TEST_PATH).iloc[:, 0]
    multiclass_y = pd.read_csv(MULTICLASS_TEST_PATH).iloc[:, 0]
    return binary_y, multiclass_y


@st.cache_data(show_spinner=False)
def load_comparison_reports():
    binary_report = pd.read_csv(BINARY_COMPARISON_PATH)
    multiclass_report = pd.read_csv(MULTICLASS_COMPARISON_PATH)
    return binary_report, multiclass_report



@st.cache_data(show_spinner=False)
def load_validation_data():
    binary_validation_report = pd.read_csv(BINARY_VALIDATION_REPORT_PATH)
    binary_validation_matrix = pd.read_csv(BINARY_VALIDATION_MATRIX_PATH, index_col=0)
    binary_validation_predictions = pd.read_csv(BINARY_VALIDATION_PREDICTIONS_PATH)

    multiclass_validation_report = pd.read_csv(MULTICLASS_VALIDATION_REPORT_PATH)
    multiclass_validation_matrix = pd.read_csv(MULTICLASS_VALIDATION_MATRIX_PATH, index_col=0)
    multiclass_validation_predictions = pd.read_csv(MULTICLASS_VALIDATION_PREDICTIONS_PATH)

    return (
        binary_validation_report,
        binary_validation_matrix,
        binary_validation_predictions,
        multiclass_validation_report,
        multiclass_validation_matrix,
        multiclass_validation_predictions
    )


def get_actual_predicted_columns(dataframe):
    """Find actual and predicted columns, with a safe fallback to the first two columns."""
    normalized = {str(col).strip().lower().replace("_", " ").replace("-", " "): col
                  for col in dataframe.columns}

    actual_col = next(
        (normalized[key] for key in normalized
         if key in ("actual", "true", "true label", "actual label", "y true", "ground truth")),
        None
    )
    predicted_col = next(
        (normalized[key] for key in normalized
         if key in ("predicted", "prediction", "predicted label", "y predicted", "pred")),
        None
    )

    if actual_col is None or predicted_col is None:
        if len(dataframe.columns) < 2:
            raise ValueError("Validation predictions file must contain actual and predicted columns.")
        actual_col, predicted_col = dataframe.columns[:2]

    return actual_col, predicted_col


def calculate_validation_metrics(predictions):
    actual_col, predicted_col = get_actual_predicted_columns(predictions)
    actual = predictions[actual_col]
    predicted = predictions[predicted_col]

    return {
        "Accuracy": accuracy_score(actual, predicted),
        "Precision": precision_score(actual, predicted, average="weighted", zero_division=0),
        "Recall": recall_score(actual, predicted, average="weighted", zero_division=0),
        "Weighted F1": f1_score(actual, predicted, average="weighted", zero_division=0),
        "Macro F1": f1_score(actual, predicted, average="macro", zero_division=0),
        "Actual": actual,
        "Predicted": predicted
    }


def render_validation_metrics(metrics):
    cols = st.columns(5)
    metric_items = [
        ("ACCURACY", metrics["Accuracy"]),
        ("WEIGHTED PRECISION", metrics["Precision"]),
        ("WEIGHTED RECALL", metrics["Recall"]),
        ("WEIGHTED F1", metrics["Weighted F1"]),
        ("MACRO F1", metrics["Macro F1"])
    ]

    for column, (label, value) in zip(cols, metric_items):
        with column:
            metric_card(label, f"{value * 100:.2f}%", "Held-out validation set")


def render_confusion_matrix(actual, predicted, binary=False):
    if binary:
        labels = [0, 1]
        display_labels = ["Benign", "Attack"]
    else:
        labels = sorted(pd.Series(actual).astype(str).unique().tolist())

    matrix = confusion_matrix(
        pd.Series(actual).astype(str),
        pd.Series(predicted).astype(str),
        labels=[str(x) for x in labels]
    )

    if not binary:
        display_labels = labels

    matrix_df = pd.DataFrame(
        matrix,
        index=[f"Actual: {x}" for x in display_labels],
        columns=[f"Predicted: {x}" for x in display_labels]
    )

    fig = px.imshow(
        matrix_df,
        text_auto=True,
        aspect="auto",
        color_continuous_scale=["#0b1424", "#075985", "#00c8ff"]
    )
    fig.update_layout(
        title="Confusion Matrix",
        coloraxis_showscale=False
    )
    st.plotly_chart(make_chart_layout(fig, max(380, min(650, 30 * len(display_labels) + 180))),
                    use_container_width=True)


def render_classification_report(actual, predicted):
    report_dict = classification_report(
        actual,
        predicted,
        output_dict=True,
        zero_division=0
    )
    report_df = pd.DataFrame(report_dict).transpose()
    report_df = report_df.rename(columns={
        "precision": "Precision",
        "recall": "Recall",
        "f1-score": "F1 Score",
        "support": "Support"
    })
    numeric_cols = ["Precision", "Recall", "F1 Score"]
    report_df[numeric_cols] = report_df[numeric_cols].round(3)
    report_df["Support"] = report_df["Support"].fillna(0).astype(int)
    st.dataframe(report_df, use_container_width=True)


def metric_card(label, value, note):
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">{label}</div>
        <div class="metric-value">{value}</div>
        <div class="metric-note">{note}</div>
    </div>
    """, unsafe_allow_html=True)


def make_chart_layout(fig, height=350):
    fig.update_layout(
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#b7c8dd", family="Inter"),
        margin=dict(l=15, r=15, t=35, b=15),
        legend=dict(
            bgcolor="rgba(0,0,0,0)",
            font=dict(color="#b7c8dd")
        ),
        xaxis=dict(
            gridcolor="rgba(130,160,190,0.10)",
            zerolinecolor="rgba(130,160,190,0.10)"
        ),
        yaxis=dict(
            gridcolor="rgba(130,160,190,0.10)",
            zerolinecolor="rgba(130,160,190,0.10)"
        )
    )
    return fig


def get_confidence(model, data):
    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(data)
        return np.max(probabilities, axis=1) * 100
    return np.full(len(data), np.nan)


def friendly_binary_label(value):
    if str(value).strip() in ["1", "1.0", "True"]:
        return "Attack"
    if str(value).strip() in ["0", "0.0", "False"]:
        return "Benign"
    return str(value)


# ============================================================
# FILE VALIDATION
# ============================================================

missing_files = check_required_files()

if missing_files:
    st.error("Required SafeNet AI files are missing.")
    for file in missing_files:
        st.write(f"- `{file}`")
    st.info("Check your models, audited data and reports folders.")
    st.stop()


# ============================================================
# LOAD PROJECT DATA
# ============================================================

try:
    binary_model, multiclass_model = load_models()
    binary_columns, multiclass_columns = load_feature_columns()
    binary_y, multiclass_y = load_test_labels()
    binary_report, multiclass_report = load_comparison_reports()
    (
        binary_validation_report,
        binary_validation_matrix,
        binary_validation_predictions,
        multiclass_validation_report,
        multiclass_validation_matrix,
        multiclass_validation_predictions
    ) = load_validation_data()

except Exception as error:
    st.error(f"Could not load SafeNet AI resources: {error}")
    st.stop()


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:

    st.markdown("""
    <div style="padding: 12px 0 25px 0;">
        <div style="font-size:29px;">🛡️</div>
        <div style="font-size:21px;font-weight:800;color:#f0f6ff;">
            SAFENET <span style="color:#00c8ff;">AI</span>
        </div>
        <div style="font-size:10px;letter-spacing:2px;color:#829bb8;">
            NETWORK SECURITY INTELLIGENCE
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")

    page = st.radio(
        "NAVIGATION",
        [
            "Overview",
            "Threat Analytics",
            "AI Detection Lab",
            "Model Performance",
            "About SafeNet"
        ],
        label_visibility="visible"
    )

    st.markdown("---")

    st.markdown("**SYSTEM STATUS**")
    st.markdown(
        '<span class="status-pill">● MODELS LOADED</span>',
        unsafe_allow_html=True
    )

    st.caption("Detection engine: Dataset-based")
    st.caption("Binary model: Decision Tree")
    st.caption("Multiclass model: Random Forest")

    st.markdown("---")
    st.caption("SafeNet AI | Portfolio Project")
    st.caption("Version 1.0")


# ============================================================
# HEADER
# ============================================================

st.markdown("""
<div class="hero">
    <div class="hero-tag">ARTIFICIAL INTELLIGENCE / NETWORK DEFENSE</div>
    <div class="hero-title">Security Intelligence Center</div>
    <div class="hero-subtitle">
        Intelligent network anomaly detection powered by machine learning.
        Analyze network traffic and identify suspicious activity.
    </div>
</div>
""", unsafe_allow_html=True)

st.markdown(
    '<span class="status-pill">● AI ENGINE READY</span>',
    unsafe_allow_html=True
)

st.write("")


# ============================================================
# OVERVIEW PAGE
# ============================================================

if page == "Overview":

    st.markdown('<div class="section-label">SYSTEM OVERVIEW</div>', unsafe_allow_html=True)
    st.subheader("Network Security Dashboard")

    total_records = len(binary_y)
    benign_records = int((binary_y.astype(str) == "0").sum())
    attack_records = total_records - benign_records
    detection_rate = (attack_records / total_records * 100) if total_records else 0

    c1, c2, c3, c4 = st.columns(4)

    with c1:
        metric_card("TEST RECORDS", f"{total_records:,}", "Held-out test dataset")

    with c2:
        metric_card("BENIGN RECORDS", f"{benign_records:,}", "Ground-truth labels")

    with c3:
        metric_card("ATTACK RECORDS", f"{attack_records:,}", "Ground-truth labels")

    with c4:
        metric_card("ATTACK SHARE", f"{detection_rate:.1f}%", "Share of test records")

    st.write("")
    left, right = st.columns([1.15, 0.85])

    with left:
        st.markdown("### Traffic Classification")
        traffic_data = pd.DataFrame({
            "Traffic Type": ["Benign", "Attack"],
            "Records": [benign_records, attack_records]
        })

        fig = px.pie(
            traffic_data,
            names="Traffic Type",
            values="Records",
            hole=0.68,
            color="Traffic Type",
            color_discrete_map={
                "Benign": "#00cba0",
                "Attack": "#ff5470"
            }
        )

        fig.update_traces(
            textinfo="percent",
            textfont_size=13,
            marker=dict(line=dict(color="#0b1424", width=3))
        )

        fig.add_annotation(
            text=f"{total_records:,}<br><sup>TEST RECORDS</sup>",
            showarrow=False,
            font=dict(size=20, color="#edf6ff")
        )

        st.plotly_chart(make_chart_layout(fig, 370), use_container_width=True)

    with right:
        st.markdown("### Detection Models")

        st.markdown("""
        <div class="panel">
            <div style="color:#00c8ff;font-size:11px;font-weight:700;letter-spacing:1px;">
                BINARY CLASSIFICATION
            </div>
            <h3 style="margin-bottom:3px;">Decision Tree</h3>
            <div style="color:#9eb2cc;font-size:13px;">
                Identifies benign and malicious traffic.
            </div>
            <br>
            <span class="status-pill">96.98% TEST ACCURACY</span>
        </div>
        <br>
        <div class="panel">
            <div style="color:#00c8ff;font-size:11px;font-weight:700;letter-spacing:1px;">
                MULTICLASS CLASSIFICATION
            </div>
            <h3 style="margin-bottom:3px;">Random Forest</h3>
            <div style="color:#9eb2cc;font-size:13px;">
                Classifies traffic into attack categories.
            </div>
            <br>
            <span class="status-pill">85.61% TEST ACCURACY</span>
        </div>
        """, unsafe_allow_html=True)

    st.write("")
    st.markdown("### Attack Category Distribution")

    class_counts = multiclass_y.astype(str).value_counts().reset_index()
    class_counts.columns = ["Attack Category", "Records"]
    class_counts = class_counts.sort_values("Records", ascending=True)

    fig = px.bar(
        class_counts,
        x="Records",
        y="Attack Category",
        orientation="h",
        color="Records",
        color_continuous_scale=["#075985", "#00c8ff"]
    )

    fig.update_layout(coloraxis_showscale=False)
    st.plotly_chart(make_chart_layout(fig, 520), use_container_width=True)

    st.caption(
        "All counts and distributions on this page come from the held-out test labels. "
        "They describe the test sample, not a live network."
    )


# ============================================================
# THREAT ANALYTICS PAGE
# ============================================================

elif page == "Threat Analytics":

    st.markdown('<div class="section-label">THREAT INTELLIGENCE</div>', unsafe_allow_html=True)
    st.subheader("Traffic & Attack Analytics")
    st.caption("Dataset intelligence | Based on ground-truth labels in the held-out test set")

    class_counts = multiclass_y.astype(str).value_counts().rename_axis("Category").reset_index(name="Records")
    class_counts["Share (%)"] = (class_counts["Records"] / max(len(multiclass_y), 1) * 100).round(2)
    class_counts = class_counts.sort_values("Records", ascending=False).reset_index(drop=True)

    total_records = int(class_counts["Records"].sum())
    category_count = int(class_counts["Category"].nunique())
    top_category = str(class_counts.iloc[0]["Category"]) if not class_counts.empty else "N/A"
    top_share = float(class_counts.iloc[0]["Share (%)"]) if not class_counts.empty else 0.0

    # Transparent category grouping for dashboard triage only.
    # These labels are heuristic groupings, not model-generated incident severity.
    high_categories = {"ddos", "dos", "ransomware", "backdoor", "bot", "infiltration", "shellcode", "worms", "exploits"}
    elevated_categories = {"reconnaissance", "scanning", "brute force", "password", "mitm", "injection", "xss", "fuzzers", "theft"}

    def analytics_severity(category):
        key = str(category).strip().lower()
        if key in {"benign", "normal"}:
            return "Benign"
        if key in high_categories:
            return "High (heuristic)"
        if key in elevated_categories:
            return "Elevated (heuristic)"
        return "Review (heuristic)"

    class_counts["Triage Group"] = class_counts["Category"].apply(analytics_severity)

    high_records = int(class_counts.loc[class_counts["Triage Group"] == "High (heuristic)", "Records"].sum())
    elevated_records = int(class_counts.loc[class_counts["Triage Group"] == "Elevated (heuristic)", "Records"].sum())
    benign_records = int(class_counts.loc[class_counts["Triage Group"] == "Benign", "Records"].sum())

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        metric_card("TEST RECORDS", f"{total_records:,}", "Held-out labelled records")
    with k2:
        metric_card("CATEGORIES", f"{category_count}", "Distinct dataset labels")
    with k3:
        metric_card("TOP CATEGORY", top_category, f"{top_share:.2f}% of test records")
    with k4:
        metric_card("HIGH TRIAGE GROUP", f"{high_records:,}", "Heuristic category grouping")

    st.markdown("---")
    st.markdown("### Attack Category Intelligence")

    left, right = st.columns([1.15, 0.85])
    with left:
        st.markdown("#### Category Volume")
        bar_data = class_counts.sort_values("Records", ascending=True)
        fig = px.bar(
            bar_data,
            x="Records",
            y="Category",
            orientation="h",
            color="Triage Group",
            color_discrete_map={
                "Benign": "#00cba0",
                "High (heuristic)": "#ff5470",
                "Elevated (heuristic)": "#ffb454",
                "Review (heuristic)": "#00b9d9"
            },
            hover_data={"Share (%)": ":.2f", "Records": ":,", "Triage Group": True}
        )
        fig.update_layout(legend_title_text="Triage grouping")
        st.plotly_chart(make_chart_layout(fig, max(420, 22 * len(bar_data) + 100)), use_container_width=True)

    with right:
        st.markdown("#### Dataset Composition")
        fig = px.pie(
            class_counts,
            names="Category",
            values="Records",
            hole=0.62,
            hover_data=["Share (%)"]
        )
        fig.update_traces(textposition="inside", textinfo="percent", marker=dict(line=dict(color="#0b1424", width=2)))
        fig.add_annotation(
            text=f"{total_records:,}<br><sup>LABELLED RECORDS</sup>",
            showarrow=False,
            font=dict(size=18, color="#edf6ff")
        )
        st.plotly_chart(make_chart_layout(fig, 420), use_container_width=True)

    st.markdown("### Triage Overview")
    t1, t2, t3 = st.columns(3)
    with t1:
        metric_card("BENIGN LABELS", f"{benign_records:,}", "Ground-truth benign category")
    with t2:
        metric_card("ELEVATED GROUP", f"{elevated_records:,}", "Heuristic category grouping")
    with t3:
        metric_card("HIGH GROUP", f"{high_records:,}", "Heuristic category grouping")

    st.markdown("### Explore Category Records")
    selected_categories = st.multiselect(
        "Filter categories",
        options=class_counts["Category"].tolist(),
        default=class_counts["Category"].tolist()
    )
    filtered_counts = class_counts[class_counts["Category"].isin(selected_categories)].copy()

    if filtered_counts.empty:
        st.info("Select at least one category to display its statistics.")
    else:
        display_counts = filtered_counts[["Category", "Records", "Share (%)", "Triage Group"]].copy()
        st.dataframe(display_counts, use_container_width=True, hide_index=True)
        st.download_button(
            "DOWNLOAD CATEGORY ANALYTICS",
            data=display_counts.to_csv(index=False).encode("utf-8"),
            file_name="safenet_category_analytics.csv",
            mime="text/csv",
            use_container_width=True
        )

    st.info(
        "Interpretation note: counts and shares are calculated from the held-out test labels, "
        "not from live traffic. Triage groups are transparent, rule-based dashboard labels "
        "for exploration only; they are not model predictions, calibrated risk scores, "
        "or confirmed incident severity."
    )


# ============================================================
# AI DETECTION LAB
# ============================================================

elif page == "AI Detection Lab":

    st.markdown('<div class="section-label">MACHINE LEARNING ENGINE</div>', unsafe_allow_html=True)
    st.subheader("AI Traffic Detection Lab")

    st.write(
        "Upload a CSV containing the same numeric network features used during training. "
        "SafeNet AI will run both trained classifiers on the uploaded records."
    )

    st.info(
        "This is offline dataset analysis. It does not capture or monitor live network traffic."
    )

    uploaded_file = st.file_uploader(
        "Upload Network Traffic CSV",
        type=["csv"],
        help="CSV must contain all training feature columns."
    )

    if uploaded_file is not None:

        try:
            input_df = pd.read_csv(uploaded_file)

            st.markdown("### Uploaded Dataset")
            st.write(f"Records: **{len(input_df):,}**")
            st.write(f"Columns: **{len(input_df.columns)}**")

            st.dataframe(input_df.head(8), use_container_width=True)

            missing_binary = [
                col for col in binary_columns if col not in input_df.columns
            ]

            missing_multi = [
                col for col in multiclass_columns if col not in input_df.columns
            ]

            missing = sorted(set(missing_binary + missing_multi))

            if missing:
                st.error(
                    f"Your CSV is missing {len(missing)} required model features."
                )
                st.code(", ".join(missing))
                st.stop()

            if len(input_df) == 0:
                st.warning("The uploaded CSV contains no records.")
                st.stop()

            if len(input_df) > 50000:
                st.warning(
                    "For memory safety, upload a maximum of 50,000 records at a time."
                )
                st.stop()

            if st.button("RUN AI DETECTION", use_container_width=True):

                with st.spinner("Analyzing network traffic with both AI models..."):

                    binary_input = input_df[binary_columns].copy()
                    multiclass_input = input_df[multiclass_columns].copy()

                    binary_input = binary_input.apply(
                        pd.to_numeric, errors="coerce"
                    )

                    multiclass_input = multiclass_input.apply(
                        pd.to_numeric, errors="coerce"
                    )

                    binary_input = binary_input.replace(
                        [np.inf, -np.inf], np.nan
                    )

                    multiclass_input = multiclass_input.replace(
                        [np.inf, -np.inf], np.nan
                    )

                    binary_predictions = binary_model.predict(binary_input)
                    multiclass_predictions = multiclass_model.predict(multiclass_input)

                    binary_confidence = get_confidence(
                        binary_model, binary_input
                    )

                    multiclass_confidence = get_confidence(
                        multiclass_model, multiclass_input
                    )

                    results = pd.DataFrame({
                        "Binary Prediction": [
                            friendly_binary_label(x) for x in binary_predictions
                        ],
                        "Binary Confidence (%)": np.round(binary_confidence, 2),
                        "Predicted Category": multiclass_predictions,
                        "Category Confidence (%)": np.round(multiclass_confidence, 2)
                    })

                    results.insert(
                        0,
                        "Record ID",
                        [f"REC-{i + 1:05d}" for i in range(len(results))]
                    )

                    st.session_state["safenet_results"] = results

        except Exception as error:
            st.error(f"Detection failed: {error}")

    if "safenet_results" in st.session_state:

        results = st.session_state["safenet_results"]

        st.markdown("---")
        st.markdown("### Detection Results")

        total = len(results)
        attacks = int((results["Binary Prediction"] == "Attack").sum())
        benign = total - attacks

        a, b, c = st.columns(3)

        with a:
            metric_card("ANALYZED RECORDS", f"{total:,}", "Uploaded dataset")

        with b:
            metric_card("PREDICTED ATTACKS", f"{attacks:,}", "Binary model output")

        with c:
            metric_card("PREDICTED BENIGN", f"{benign:,}", "Binary model output")

        st.write("")

        result_filter = st.selectbox(
            "Filter detection results",
            ["All Records", "Attack Only", "Benign Only"]
        )

        if result_filter == "Attack Only":
            display_results = results[
                results["Binary Prediction"] == "Attack"
            ]
        elif result_filter == "Benign Only":
            display_results = results[
                results["Binary Prediction"] == "Benign"
            ]
        else:
            display_results = results

        st.dataframe(
            display_results,
            use_container_width=True,
            hide_index=True
        )

        csv_data = results.to_csv(index=False).encode("utf-8")

        st.download_button(
            "DOWNLOAD DETECTION REPORT",
            data=csv_data,
            file_name="safenet_detection_report.csv",
            mime="text/csv",
            use_container_width=True
        )


# ============================================================
# MODEL PERFORMANCE PAGE
# ============================================================

elif page == "Model Performance":

    st.markdown('<div class="section-label">MODEL EVALUATION</div>', unsafe_allow_html=True)
    st.subheader("Machine Learning Performance")

    st.write(
        "Validated performance of the selected models on held-out test records, "
        "alongside the original model comparison results."
    )

    binary_metrics = calculate_validation_metrics(binary_validation_predictions)
    multiclass_metrics = calculate_validation_metrics(multiclass_validation_predictions)

    st.markdown("### Selected Model Validation")
    summary_left, summary_right = st.columns(2)

    with summary_left:
        st.markdown("#### Binary Classifier | Decision Tree")
        render_validation_metrics(binary_metrics)
        st.caption("Benign vs Attack classification")

    with summary_right:
        st.markdown("#### Multiclass Classifier | Random Forest")
        render_validation_metrics(multiclass_metrics)
        st.caption("Attack-category classification")

    st.markdown("---")
    binary_tab, multiclass_tab, comparison_tab = st.tabs([
        "Binary Validation",
        "Multiclass Validation",
        "Model Comparisons"
    ])

    with binary_tab:
        st.markdown("### Binary Classification Results")
        st.write(
            f"Correct predictions: **{int((binary_metrics['Actual'].astype(str) == binary_metrics['Predicted'].astype(str)).sum()):,}** "
            f"out of **{len(binary_metrics['Actual']):,}** records."
        )

        st.markdown("#### Confusion Matrix")
        render_confusion_matrix(
            binary_metrics["Actual"],
            binary_metrics["Predicted"],
            binary=True
        )

        st.markdown("#### Class-wise Performance")
        render_classification_report(
            binary_metrics["Actual"],
            binary_metrics["Predicted"]
        )

        st.download_button(
            "DOWNLOAD BINARY VALIDATION PREDICTIONS",
            data=binary_validation_predictions.to_csv(index=False).encode("utf-8"),
            file_name="binary_validation_predictions.csv",
            mime="text/csv"
        )

    with multiclass_tab:
        st.markdown("### Multiclass Classification Results")
        st.write(
            f"Correct predictions: **{int((multiclass_metrics['Actual'].astype(str) == multiclass_metrics['Predicted'].astype(str)).sum()):,}** "
            f"out of **{len(multiclass_metrics['Actual']):,}** records."
        )

        st.markdown("#### Confusion Matrix")
        render_confusion_matrix(
            multiclass_metrics["Actual"],
            multiclass_metrics["Predicted"],
            binary=False
        )

        st.markdown("#### Class-wise Performance")
        render_classification_report(
            multiclass_metrics["Actual"],
            multiclass_metrics["Predicted"]
        )

        st.download_button(
            "DOWNLOAD MULTICLASS VALIDATION PREDICTIONS",
            data=multiclass_validation_predictions.to_csv(index=False).encode("utf-8"),
            file_name="multiclass_validation_predictions.csv",
            mime="text/csv"
        )

    with comparison_tab:
        st.markdown("### Binary Model Comparison")
        st.dataframe(
            binary_report.sort_values("Macro F1", ascending=False),
            use_container_width=True,
            hide_index=True
        )

        fig = px.bar(
            binary_report,
            x="Model",
            y=["Accuracy", "Macro F1", "Weighted F1"],
            barmode="group",
            title="Binary Model Comparison",
            color_discrete_sequence=["#00c8ff", "#00cba0", "#658cff"]
        )
        st.plotly_chart(make_chart_layout(fig, 380), use_container_width=True)

        st.markdown("---")
        st.markdown("### Multiclass Model Comparison")
        st.dataframe(
            multiclass_report.sort_values("Macro F1", ascending=False),
            use_container_width=True,
            hide_index=True
        )

        fig = px.bar(
            multiclass_report,
            x="Model",
            y=["Accuracy", "Macro F1", "Weighted F1"],
            barmode="group",
            title="Multiclass Model Comparison",
            color_discrete_sequence=["#00c8ff", "#00cba0", "#658cff"]
        )
        st.plotly_chart(make_chart_layout(fig, 380), use_container_width=True)

    st.caption(
        "Metrics are calculated from held-out validation predictions. "
        "They do not guarantee performance on unseen live network traffic."
    )


# ============================================================
# ABOUT PAGE
# ============================================================

elif page == "About SafeNet":

    st.markdown('<div class="section-label">PROJECT INFORMATION</div>', unsafe_allow_html=True)
    st.subheader("About SafeNet AI")

    st.markdown("""
    <div class="panel">
        <h2 style="color:#00c8ff !important;">🛡️ SafeNet AI</h2>
        <p style="font-size:15px;color:#c2d3e8;">
            SafeNet AI is an AI-powered network anomaly detection system
            designed to analyze network traffic and classify suspicious
            activity using machine learning.
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.write("")

    st.markdown("### Technology Stack")

    tech1, tech2, tech3 = st.columns(3)

    with tech1:
        st.markdown("""
        <div class="panel">
            <h3>Python</h3>
            <p>Core programming language</p>
        </div>
        """, unsafe_allow_html=True)

    with tech2:
        st.markdown("""
        <div class="panel">
            <h3>Scikit-learn</h3>
            <p>Machine learning models</p>
        </div>
        """, unsafe_allow_html=True)

    with tech3:
        st.markdown("""
        <div class="panel">
            <h3>Streamlit + Plotly</h3>
            <p>Interactive dashboard and charts</p>
        </div>
        """, unsafe_allow_html=True)

    st.write("")
    st.markdown("### Detection Architecture")

    st.code("""
Network Traffic Dataset
          |
          v
Data Preprocessing
          |
          v
Feature Engineering
          |
          v
+---------------------------+
|      Binary Model         |
|      Decision Tree        |
+---------------------------+
          |
          v
 Benign / Attack
          |
          v
+---------------------------+
|     Multiclass Model      |
|       Random Forest       |
+---------------------------+
          |
          v
 Attack Category Prediction
          |
          v
   SafeNet AI Dashboard
""", language="text")

    st.markdown("---")
    st.caption(
        "SafeNet AI | Academic and portfolio project | "
        "Dataset-based network traffic analysis"
    )


# ============================================================
# FOOTER
# ============================================================

st.markdown("---")

st.markdown("""
<div style="text-align:center;padding:12px;color:#637b98;font-size:11px;">
    SAFENET AI &nbsp; • &nbsp; NETWORK SECURITY INTELLIGENCE
    <br>
    Machine Learning Powered Network Anomaly Detection
</div>
""", unsafe_allow_html=True)
