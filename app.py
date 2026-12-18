import streamlit as st
import pandas as pd
import altair as alt
import joblib
import re
from pathlib import Path

# --- Page Config ---
st.set_page_config(
    page_title="BBC News AI Classifier",
    page_icon="📰",
    layout="wide",
)

# --- Custom CSS ---
st.markdown("""
    <style>
    .main-title {
        font-size: 2.4rem;
        font-weight: 800;
        background: linear-gradient(90deg, #1E3A8A, #3B82F6, #10B981);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.2rem;
    }
    .subtitle {
        color: #6B7280;
        font-size: 1.05rem;
        margin-bottom: 1.5rem;
    }
    .prediction-card {
        padding: 1.5rem;
        border-radius: 14px;
        color: white;
        text-align: center;
        box-shadow: 0 4px 14px rgba(0, 0, 0, 0.12);
        margin-bottom: 1rem;
    }
    .stat-box {
        background-color: #F3F4F6;
        border-radius: 10px;
        padding: 0.8rem 1rem;
        text-align: center;
        border: 1px solid #E5E7EB;
    }
    .stat-value {
        font-size: 1.3rem;
        font-weight: 700;
        color: #111827;
    }
    .stat-label {
        font-size: 0.75rem;
        color: #6B7280;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
    </style>
""", unsafe_allow_html=True)

# --- Category Styling ---
CATEGORY_META = {
    "business": {"emoji": "💼", "color": "#1E40AF", "label": "Business"},
    "entertainment": {"emoji": "🎬", "color": "#9333EA", "label": "Entertainment"},
    "politics": {"emoji": "🏛️", "color": "#B91C1C", "label": "Politics"},
    "sport": {"emoji": "⚽", "color": "#059669", "label": "Sport"},
    "tech": {"emoji": "💻", "color": "#0284C7", "label": "Tech"},
}

SAMPLES = {
    "💼 Business": "Quarterly profits surged after strong ad sales and rising demand across global markets. Analysts expect the central bank to hold interest rates steady.",
    "⚽ Sport": "The striker scored a dramatic stoppage-time winner to seal the championship trophy after a thrilling second-half comeback at the stadium.",
    "💻 Tech": "Cybersecurity researchers warned of a new software vulnerability affecting millions of internet users, urging immediate security patches.",
    "🏛️ Politics": "Lawmakers debated the new election reform bill in parliament today ahead of next month's crucial general vote.",
    "🎬 Entertainment": "The indie film won top honors at the annual awards ceremony, earning praise for its screenplay and lead performance.",
}

# --- Load Saved count_pipeline (Path-safe for VS Code) ---
MODEL_PATH = Path(__file__).parent / "BBC_Model.pkl"

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

if not MODEL_PATH.exists():
    st.error(f"⚠️ Could not find `BBC_Model.pkl` at `{MODEL_PATH}`. Place `app.py` and `BBC_Model.pkl` in the same folder.")
    st.stop()

count_pipeline = load_model()

# --- Header ---
st.markdown('<div class="main-title">📰 BBC News AI Classifier</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">Powered by CountVectorizer + Multinomial Naive Bayes (97.65% Test Accuracy)</div>', unsafe_allow_html=True)

# --- Sidebar ---
with st.sidebar:
    st.header("⚡ Quick Test Samples")
    for label, text in SAMPLES.items():
        if st.button(label, use_container_width=True):
            st.session_state["article_input"] = text

    st.divider()
    st.markdown("**Model Details**")
    st.caption("Pipeline: `CountVectorizer(max_features=5000)` + `MultinomialNB()`")
    st.caption("Train / Test: 1,701 / 426 articles")
    st.caption("Accuracy: **97.65%**")

# --- Main Layout ---
col_input, col_result = st.columns([1.2, 1], gap="large")

with col_input:
    st.subheader("📝 Enter News Article")
    user_text = st.text_area(
        "Paste headline or full text below:",
        value=st.session_state.get("article_input", ""),
        height=240,
        placeholder="Paste a news headline or article here...",
        label_visibility="collapsed",
    )

    predict_btn = st.button("🚀 Analyze & Classify", type="primary", use_container_width=True)

    if user_text.strip():
        words = len(re.findall(r"\w+", user_text))
        chars = len(user_text)
        read_sec = max(1, round((words / 200) * 60))

        m1, m2, m3 = st.columns(3)
        m1.markdown(f'<div class="stat-box"><div class="stat-value">{words}</div><div class="stat-label">Words</div></div>', unsafe_allow_html=True)
        m2.markdown(f'<div class="stat-box"><div class="stat-value">{chars}</div><div class="stat-label">Characters</div></div>', unsafe_allow_html=True)
        m3.markdown(f'<div class="stat-box"><div class="stat-value">{read_sec}s</div><div class="stat-label">Est. Read</div></div>', unsafe_allow_html=True)

with col_result:
    st.subheader("📊 Prediction Results")

    if predict_btn and user_text.strip():
        pred_class = count_pipeline.predict([user_text])[0]
        probs = count_pipeline.predict_proba([user_text])[0]
        classes = count_pipeline.classes_
        confidence = float(max(probs)) * 100
        meta = CATEGORY_META.get(pred_class, {"emoji": "📌", "color": "#374151", "label": pred_class.title()})

        st.markdown(f"""
            <div class="prediction-card" style="background-color: {meta['color']};">
                <div style="font-size: 2.5rem;">{meta['emoji']}</div>
                <div style="font-size: 1.8rem; font-weight: 800; margin: 0.2rem 0;">{meta['label']}</div>
                <div style="font-size: 1rem; opacity: 0.9;">Confidence: <strong>{confidence:.1f}%</strong></div>
            </div>
        """, unsafe_allow_html=True)

        prob_df = pd.DataFrame({
            "Category": [CATEGORY_META.get(c, {"label": c.title()})["label"] for c in classes],
            "Probability": probs * 100,
            "Color": [CATEGORY_META.get(c, {"color": "#6B7280"})["color"] for c in classes],
        }).sort_values("Probability", ascending=False)

        chart = (
            alt.Chart(prob_df)
            .mark_bar(cornerRadiusTopRight=6, cornerRadiusBottomRight=6)
            .encode(
                x=alt.X("Probability:Q", scale=alt.Scale(domain=[0, 100]), title="Confidence (%)"),
                y=alt.Y("Category:N", sort="-x", title=None),
                color=alt.Color("Color:N", scale=None, legend=None),
                tooltip=[
                    alt.Tooltip("Category:N"),
                    alt.Tooltip("Probability:Q", format=".1f", title="Confidence (%)"),
                ],
            )
            .properties(height=220)
        )
        st.altair_chart(chart, use_container_width=True)

    elif predict_btn:
        st.warning("Please enter some text or click a sample in the sidebar first.")
    else:
        st.info("👈 Paste an article or choose a quick sample from the sidebar, then click **Analyze & Classify**.")