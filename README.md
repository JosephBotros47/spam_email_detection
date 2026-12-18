from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

# ---------------------------------------------------------
# Paths: keep app.py beside spam_pipeline.pkl and project files
# ---------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "spam_pipeline.pkl"
DATA_PATH = BASE_DIR / "spam_emails.csv"
CHART_PATH = BASE_DIR / "count_spam.png"

st.set_page_config(
    page_title="Spam Filter | AI Detector",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------
# Hacker / terminal-inspired theme
# ---------------------------------------------------------
st.markdown(
    """
    <style>
    :root {
        --neon: #39ff88;
        --neon-soft: #a5ffc9;
        --panel: #101713;
        --panel-2: #151e19;
        --line: #254333;
        --muted: #9bb2a3;
    }

    .stApp {
        background:
            radial-gradient(circle at 85% 5%, rgba(57,255,136,.08), transparent 25%),
            linear-gradient(135deg, #070b09 0%, #0b100d 55%, #080d0a 100%);
        color: #e8f5ec;
    }

    [data-testid="stSidebar"] {
        background: #080e0a;
        border-right: 1px solid var(--line);
    }

    [data-testid="stHeader"] {
        background: rgba(7, 11, 9, .88);
    }

    h1, h2, h3 {
        color: #effff4 !important;
        letter-spacing: -.4px;
    }

    p, label, .stMarkdown, [data-testid="stMetricLabel"] {
        color: #d1e5d8;
    }

    .terminal-kicker {
        color: var(--neon);
        font-family: monospace;
        letter-spacing: 2px;
        font-size: .82rem;
        margin-bottom: .35rem;
    }

    .hero-title {
        font-size: clamp(2rem, 4vw, 3.25rem);
        font-weight: 800;
        line-height: 1.05;
        margin: 0;
    }

    .hero-subtitle {
        color: var(--muted);
        font-size: 1rem;
        margin-top: .65rem;
    }

    .neon {
        color: var(--neon);
    }

    .panel {
        background: linear-gradient(145deg, rgba(21,30,25,.96), rgba(12,19,15,.96));
        border: 1px solid var(--line);
        border-radius: 16px;
        padding: 1.15rem 1.25rem;
        box-shadow: 0 8px 28px rgba(0,0,0,.18);
    }

    .result-label {
        color: var(--muted);
        font-family: monospace;
        font-size: .8rem;
        letter-spacing: 1.5px;
        text-transform: uppercase;
    }

    .result-spam {
        color: #ff7373;
        font-size: 2rem;
        font-weight: 800;
    }

    .result-normal {
        color: var(--neon);
        font-size: 2rem;
        font-weight: 800;
    }

    div.stButton > button {
        background: var(--neon);
        color: #061009;
        border: 0;
        border-radius: 10px;
        min-height: 2.8rem;
        font-weight: 800;
        transition: .2s ease;
    }

    div.stButton > button:hover {
        background: #a5ffc9;
        color: #061009;
        box-shadow: 0 0 18px rgba(57,255,136,.22);
        border: 0;
    }

    [data-testid="stSidebar"] div.stButton > button {
        background: #17221b !important;
        color: #b8cbbd !important;
        border: 1px solid #294333 !important;
        border-radius: 9px;
        min-height: 2.35rem;
        font-weight: 600;
        box-shadow: none !important;
    }

    [data-testid="stSidebar"] div.stButton > button:hover {
        background: #202f25 !important;
        color: #e5f5e9 !important;
        border-color: #42634c !important;
        box-shadow: none !important;
    }

    .stTextArea textarea {
        background: #0b120e !important;
        color: #effff4 !important;
        border: 1px solid #315640 !important;
        border-radius: 12px !important;
    }

    [data-testid="stMetric"] {
        background: var(--panel);
        border: 1px solid var(--line);
        padding: 14px;
        border-radius: 12px;
    }

    [data-testid="stMetricValue"] {
        color: var(--neon) !important;
    }

    .small-note {
        color: var(--muted);
        font-size: .82rem;
    }

    hr {
        border-color: var(--line);
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------
# Load the saved end-to-end pipeline
# spam_pipeline.pkl already contains TF-IDF + LogisticRegression
# ---------------------------------------------------------
@st.cache_resource
def load_pipeline(model_path: str, modified_time: float):
    return joblib.load(model_path)


def get_pipeline():
    if not MODEL_PATH.exists():
        st.error(
            "Model file not found. Put **spam_pipeline.pkl** in the same "
            "folder as **app.py**."
        )
        st.code("app.py\nspam_pipeline.pkl\nspam_emails.csv\ncount_spam.png")
        st.stop()

    try:
        return load_pipeline(str(MODEL_PATH), MODEL_PATH.stat().st_mtime)
    except Exception as exc:
        st.error(f"Could not load spam_pipeline.pkl: {exc}")
        st.stop()


def classify_email(pipeline, email_text: str):
    """Predict using the exact saved sklearn Pipeline."""
    if hasattr(pipeline, "predict_proba"):
        probabilities = pipeline.predict_proba([email_text])[0]
        classes = list(pipeline.classes_)

        # In this project: 1 = Spam, 0 = Normal Email.
        if 1 in classes:
            spam_index = classes.index(1)
            spam_probability = float(probabilities[spam_index])
            is_spam = spam_probability >= 0.50
            return is_spam, spam_probability

    prediction = pipeline.predict([email_text])[0]
    is_spam = str(prediction).strip().lower() in {"1", "spam", "true"}
    return is_spam, None


# ---------------------------------------------------------
# Sidebar
# ---------------------------------------------------------
with st.sidebar:
    st.markdown("## 🛡️ SPAM FILTER")
    st.markdown('<p class="terminal-kicker">SYSTEM CONTROL PANEL</p>', unsafe_allow_html=True)
    st.markdown("---")

    st.markdown("---")
    st.markdown("**Project files**")
    for filename in ["spam_pipeline.pkl", "spam_emails.csv", "count_spam.png"]:
        path = BASE_DIR / filename
        status = "ONLINE" if path.exists() else "NOT FOUND"
        color = "#39ff88" if path.exists() else "#ff7373"
        st.markdown(
            f'<p class="small-note">● <span style="color:{color}">{status}</span> '
            f'&nbsp; {filename}</p>',
            unsafe_allow_html=True,
        )

    if st.button("Clear detection history", use_container_width=True):
        st.session_state["history"] = []
        st.rerun()

    st.markdown("---")
    st.markdown('<p class="small-note">MODEL: TF-IDF + LOGISTIC REGRESSION</p>', unsafe_allow_html=True)
    st.markdown('<p class="small-note">INPUT FEATURE: email text</p>', unsafe_allow_html=True)


# ---------------------------------------------------------
# Header
# ---------------------------------------------------------
st.markdown('<p class="terminal-kicker">[ SYSTEM ONLINE ] &nbsp; [ EMAIL SECURITY ]</p>', unsafe_allow_html=True)
st.markdown(
    '<p class="hero-title">Spam <span class="neon">Filter</span></p>',
    unsafe_allow_html=True,
)
st.markdown(
    '<p class="hero-subtitle">Analyze an email and detect whether it is Spam or a Normal Email.</p>',
    unsafe_allow_html=True,
)
st.markdown("---")

pipeline = get_pipeline()
if "history" not in st.session_state:
    st.session_state["history"] = []

detect_tab, dataset_tab = st.tabs(["⌁  EMAIL DETECTOR", "▦  DATASET OVERVIEW"])

# ---------------------------------------------------------
# Detector tab
# ---------------------------------------------------------
with detect_tab:
    left, right = st.columns([1.35, 0.85], gap="large")

    with left:
        st.markdown("### Enter email content")
        with st.form("email_detection_form"):
            email_text = st.text_area(
                "Email message",
                height=230,
                placeholder="Paste the email text here...",
                label_visibility="collapsed",
            )
            submitted = st.form_submit_button("ANALYZE EMAIL  →", use_container_width=True)

        if submitted:
            cleaned_text = email_text.strip()
            if not cleaned_text:
                st.warning("Please enter an email message first.")
            else:
                try:
                    is_spam, spam_probability = classify_email(
                        pipeline, cleaned_text
                    )
                    result = {
                        "email": cleaned_text,
                        "label": "Spam" if is_spam else "Normal Email",
                        "spam_probability": spam_probability,
                    }
                    st.session_state["last_result"] = result
                    st.session_state["history"].insert(0, result)
                    st.session_state["history"] = st.session_state["history"][:10]
                except Exception as exc:
                    st.error(f"Prediction failed: {exc}")

    with right:
        st.markdown("### Detection result")
        last_result = st.session_state.get("last_result")

        if last_result:
            is_spam = last_result["label"] == "Spam"
            result_class = "result-spam" if is_spam else "result-normal"
            st.markdown(
                f"""
                <div class="panel">
                    <p class="result-label">CLASSIFICATION</p>
                    <p class="{result_class}">{last_result["label"]}</p>
                    <p class="small-note">
                        {"This message was classified as potential spam." if is_spam else "This message was classified as a normal email."}
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )

            probability = last_result["spam_probability"]
            if probability is not None:
                st.markdown("**Spam probability**")
                st.progress(probability)
                st.markdown(f"**{probability * 100:.2f}%**")
        else:
            st.markdown(
                """
                <div class="panel">
                    <p class="result-label">WAITING FOR INPUT</p>
                    <p style="font-size:1.25rem;font-weight:700;">No email analyzed yet</p>
                    <p class="small-note">Your classification result will appear here.</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown(
            """
            <div class="panel">
                <p class="result-label">HOW IT WORKS</p>
                <p><span class="neon">01</span> &nbsp; Email text is received.</p>
                <p><span class="neon">02</span> &nbsp; TF-IDF transforms the text.</p>
                <p><span class="neon">03</span> &nbsp; Logistic Regression predicts the class.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("---")
    st.markdown("### Recent detections")

    history = st.session_state["history"]
    if history:
        history_rows = []
        for item in history:
            history_rows.append(
                {
                    "Result": item["label"],
                    "Spam probability": (
                        f'{item["spam_probability"] * 100:.2f}%'
                        if item["spam_probability"] is not None
                        else "Not available"
                    ),
                    "Message": item["email"][:100] + ("..." if len(item["email"]) > 100 else ""),
                }
            )
        st.dataframe(pd.DataFrame(history_rows), use_container_width=True, hide_index=True)
    else:
        st.caption("No detection history in this session yet.")


# ---------------------------------------------------------
# Dataset tab - optional supporting files
# ---------------------------------------------------------
with dataset_tab:
    st.markdown("### Dataset overview")
    st.caption("The detector uses spam_pipeline.pkl. The CSV and chart below are displayed for project insights.")

    if DATA_PATH.exists():
        try:
            data = pd.read_csv(DATA_PATH)

            if {"text", "spam"}.issubset(data.columns):
                total = len(data)
                spam_count = int((data["spam"] == 1).sum())
                normal_count = int((data["spam"] == 0).sum())

                metric1, metric2, metric3 = st.columns(3)
                metric1.metric("Total emails", f"{total:,}")
                metric2.metric("Spam emails", f"{spam_count:,}")
                metric3.metric("Normal emails", f"{normal_count:,}")

                chart_col, sample_col = st.columns([1, 1], gap="large")

                with chart_col:
                    st.markdown("#### Spam distribution")
                    if CHART_PATH.exists():
                        st.image(str(CHART_PATH), use_container_width=True)
                    else:
                        distribution = (
                            data["spam"]
                            .map({0: "Normal Email", 1: "Spam"})
                            .value_counts()
                        )
                        st.bar_chart(distribution)

                with sample_col:
                    st.markdown("#### Dataset sample")
                    st.dataframe(
                        data[["text", "spam"]].head(10),
                        use_container_width=True,
                        hide_index=True,
                    )
            else:
                st.warning("The CSV must contain the columns: text and spam.")
                st.write("Available columns:", list(data.columns))
        except Exception as exc:
            st.error(f"Could not read spam_emails.csv: {exc}")
    else:
        st.info("spam_emails.csv was not found. Email detection still works without it.")

    st.markdown("---")
    st.markdown("### Model information")
    st.write("**Saved model:** `spam_pipeline.pkl`")
    st.write("**Pipeline steps:** TF-IDF Vectorizer → Logistic Regression")
    st.write("**Training split:** 80% training / 20% testing")
    st.write("**Random state:** 42")
    st.write("**Stratification:** enabled")
    st.caption("These settings are taken from the project's Spam_Filter.ipynb notebook.")
