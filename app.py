import streamlit as st
import numpy as np
from PIL import Image
import time

from tensorflow.keras.applications import ResNet50
from tensorflow.keras.applications.resnet50 import preprocess_input
from sklearn.metrics.pairwise import cosine_similarity

# =========================
# PAGE CONFIG
# =========================
st.set_page_config(
    page_title="Vision Retrieval Engine",
    page_icon="🛰️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# =========================
# CUSTOM CSS — dark, high-contrast, neon "tech" theme + animations
# =========================
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@500;700&family=JetBrains+Mono:wght@400;600&display=swap');

    :root {
        --bg: #0a0e1a;
        --panel: #121729;
        --panel-2: #171e35;
        --cyan: #00e5ff;
        --violet: #7c4dff;
        --pink: #ff5cad;
        --gold: #ffd166;
        --text: #eaf0ff;
        --text-dim: #9aa5c4;
        --border: rgba(0, 229, 255, 0.18);
    }

    html, body, [class*="css"] { font-family: 'Space Grotesk', sans-serif; }

    header[data-testid="stHeader"] { background: var(--bg) !important; }

    /* Animated gradient background */
    @keyframes bgshift {
        0%   { background-position: 0% 50%, 100% 0%, 0% 0%; }
        50%  { background-position: 40% 60%, 60% 40%, 0% 0%; }
        100% { background-position: 0% 50%, 100% 0%, 0% 0%; }
    }
    .stApp {
        background:
            radial-gradient(circle at 15% 0%, rgba(124, 77, 255, 0.18), transparent 40%),
            radial-gradient(circle at 85% 15%, rgba(0, 229, 255, 0.14), transparent 40%),
            linear-gradient(180deg, #080b14 0%, #0a0e1a 100%);
        background-size: 200% 200%, 200% 200%, 100% 100%;
        animation: bgshift 18s ease-in-out infinite;
    }
    .block-container { padding-top: 1.5rem; }

    @keyframes fadeUp {
        from { opacity: 0; transform: translateY(14px); }
        to   { opacity: 1; transform: translateY(0); }
    }
    @keyframes floaty {
        0%, 100% { transform: translateY(0px); }
        50% { transform: translateY(-6px); }
    }
    @keyframes glowPulse {
        0%, 100% { box-shadow: 0 0 14px rgba(0,229,255,0.25); }
        50% { box-shadow: 0 0 26px rgba(0,229,255,0.5); }
    }
    @keyframes borderSweep {
        0% { background-position: 0% 50%; }
        100% { background-position: 200% 50%; }
    }
    @keyframes shimmer {
        0% { background-position: -400px 0; }
        100% { background-position: 400px 0; }
    }

    /* Hero */
    .hero {
        position: relative;
        padding: 2.5rem 2.2rem;
        border-radius: 20px;
        background: linear-gradient(135deg, rgba(124,77,255,0.28), rgba(0,229,255,0.16), rgba(255,92,173,0.14));
        background-size: 250% 250%;
        animation: borderSweep 10s linear infinite, fadeUp 0.6s ease-out;
        border: 1px solid var(--border);
        box-shadow: 0 0 40px rgba(0, 229, 255, 0.1), inset 0 0 60px rgba(124,77,255,0.06);
        margin-bottom: 1.6rem;
        overflow: hidden;
    }
    .hero::after {
        content: "";
        position: absolute; inset: 0;
        background-image: linear-gradient(rgba(255,255,255,0.03) 1px, transparent 1px),
                           linear-gradient(90deg, rgba(255,255,255,0.03) 1px, transparent 1px);
        background-size: 26px 26px;
        pointer-events: none;
    }
    .hero-tag {
        display: inline-block;
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.72rem;
        letter-spacing: 0.14em;
        color: var(--cyan);
        background: rgba(0,229,255,0.08);
        border: 1px solid rgba(0,229,255,0.3);
        padding: 0.28rem 0.75rem;
        border-radius: 999px;
        margin-bottom: 0.9rem;
        animation: floaty 3.5s ease-in-out infinite;
    }
    .hero h1 {
        color: #ffffff;
        font-size: 2.6rem;
        font-weight: 700;
        margin: 0;
        letter-spacing: -0.01em;
        text-shadow: 0 0 30px rgba(0,229,255,0.3);
        background: linear-gradient(90deg, #ffffff, #b9e9ff, #ffffff);
        background-size: 200% auto;
        -webkit-background-clip: text;
        background-clip: text;
        animation: shimmer 6s linear infinite;
    }
    .hero p {
        color: var(--text-dim);
        font-size: 1.05rem;
        margin-top: 0.5rem;
        max-width: 640px;
    }

    /* Section titles */
    .section-title {
        display: flex; align-items: center; gap: 0.6rem;
        color: #ffffff;
        font-size: 1.25rem;
        font-weight: 700;
        margin: 1.6rem 0 0.9rem 0;
        animation: fadeUp 0.5s ease-out;
    }
    .section-title .dot {
        width: 9px; height: 9px; border-radius: 50%;
        background: var(--cyan);
        box-shadow: 0 0 10px var(--cyan), 0 0 20px var(--cyan);
        animation: glowPulse 2s ease-in-out infinite;
    }
    .section-title span.tag {
        margin-left: auto;
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.7rem;
        color: var(--text-dim);
    }

    /* Glass cards */
    .glass-card {
        background: linear-gradient(160deg, var(--panel), var(--panel-2));
        border: 1px solid var(--border);
        border-radius: 16px;
        padding: 1rem;
        box-shadow: 0 8px 24px rgba(0,0,0,0.4);
        animation: fadeUp 0.5s ease-out;
        transition: box-shadow 0.2s ease, transform 0.2s ease;
    }
    .glass-card:hover { box-shadow: 0 10px 30px rgba(0,229,255,0.12); }

    .result-card {
        background: linear-gradient(160deg, var(--panel), var(--panel-2));
        border: 1px solid var(--border);
        border-radius: 16px;
        padding: 0.7rem;
        text-align: center;
        transition: transform 0.2s cubic-bezier(.2,.8,.2,1), box-shadow 0.2s ease, border-color 0.2s ease;
        animation: fadeUp 0.5s ease-out both;
    }
    .result-card:nth-of-type(1) { animation-delay: 0.05s; }
    .result-card:nth-of-type(2) { animation-delay: 0.12s; }
    .result-card:nth-of-type(3) { animation-delay: 0.19s; }
    .result-card:nth-of-type(4) { animation-delay: 0.26s; }
    .result-card:nth-of-type(5) { animation-delay: 0.33s; }
    .result-card:hover {
        transform: translateY(-8px) scale(1.02);
        border-color: var(--cyan);
        box-shadow: 0 14px 32px rgba(0,229,255,0.2);
    }
    .similarity-badge {
        display: inline-block;
        margin-top: 0.55rem;
        padding: 0.28rem 0.75rem;
        border-radius: 999px;
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.78rem;
        font-weight: 600;
        color: #06121a;
        background: linear-gradient(135deg, var(--cyan), #7dfcff);
    }
    .rank-tag {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.72rem;
        color: var(--text-dim);
        letter-spacing: 0.08em;
    }
    .rank-tag.gold   { color: var(--gold); }
    .rank-tag.silver { color: #d7e2f0; }
    .rank-tag.bronze { color: #e2a06a; }

    /* Custom metric cards */
    .metric-box {
        background: linear-gradient(160deg, var(--panel), var(--panel-2));
        border: 1px solid var(--border);
        border-radius: 14px;
        padding: 0.9rem 1rem;
        text-align: left;
        transition: transform 0.2s ease, box-shadow 0.2s ease;
        animation: fadeUp 0.5s ease-out;
    }
    .metric-box:hover { transform: translateY(-3px); box-shadow: 0 10px 22px rgba(0,0,0,0.35); }
    .metric-box .label {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.7rem;
        letter-spacing: 0.06em;
        color: var(--text-dim);
        text-transform: uppercase;
    }
    .metric-box .value {
        font-size: 1.6rem;
        font-weight: 700;
        color: #ffffff;
        margin-top: 0.15rem;
    }
    .metric-box .value.cyan   { color: var(--cyan);   text-shadow: 0 0 16px rgba(0,229,255,0.4); }
    .metric-box .value.violet { color: #c3a8ff;       text-shadow: 0 0 16px rgba(124,77,255,0.4); }
    .metric-box .value.pink   { color: var(--pink);   text-shadow: 0 0 16px rgba(255,92,173,0.4); }

    /* Sidebar */
    section[data-testid="stSidebar"] {
        background: #0d1120;
        border-right: 1px solid var(--border);
    }
    section[data-testid="stSidebar"] * { color: var(--text) !important; }
    section[data-testid="stSidebar"] .stCaption, section[data-testid="stSidebar"] small {
        color: var(--text-dim) !important;
    }

    /* Uploader */
    div[data-testid="stFileUploader"] {
        border: 1.5px dashed rgba(0,229,255,0.35);
        border-radius: 16px;
        padding: 0.5rem;
        background: rgba(0,229,255,0.03);
        transition: border-color 0.2s ease, background 0.2s ease;
    }
    div[data-testid="stFileUploader"]:hover {
        border-color: rgba(0,229,255,0.7);
        background: rgba(0,229,255,0.06);
    }
    div[data-testid="stFileUploader"] section { background: transparent; }

    /* Progress bar accent */
    div.stProgress > div > div > div {
        background-image: linear-gradient(135deg, var(--violet), var(--cyan), var(--pink));
        background-size: 200% auto;
        animation: shimmer 2s linear infinite;
    }

    p, li, label, .stMarkdown { color: var(--text); }
    ::-webkit-scrollbar { width: 8px; height: 8px; }
    ::-webkit-scrollbar-thumb { background: rgba(0,229,255,0.3); border-radius: 8px; }

    footer {visibility: hidden;}
    #MainMenu {visibility: hidden;}
</style>
""", unsafe_allow_html=True)

# =========================
# HERO HEADER
# =========================
st.markdown("""
<div class="hero">
    <span class="hero-tag">DEEP LEARNING · COMPUTER VISION</span>
    <h1>🛰️ Vision Retrieval Engine</h1>
    <p>Upload any image and the engine scans the dataset for its closest visual matches —
    powered by ResNet50 deep feature embeddings and cosine similarity ranking.</p>
</div>
""", unsafe_allow_html=True)

# =========================
# LOAD MODEL & DATA WITH PROGRESS
# =========================
load_bar = st.progress(0)
status = st.empty()

status.text("Loading ResNet50 model...")
load_bar.progress(20)

@st.cache_resource
def load_model():
    return ResNet50(weights="imagenet", include_top=False, pooling="avg")

model = load_model()
time.sleep(0.5)
load_bar.progress(50)

status.text("Loading dataset arrays...")
images = np.load("images_array.npy")
features = np.load("resnet50_features.npy")
time.sleep(0.5)
load_bar.progress(80)

status.text("System ready ✅")
load_bar.progress(100)
time.sleep(0.5)

load_bar.empty()
status.empty()

# =========================
# SIDEBAR CONTROLS
# =========================
with st.sidebar:
    st.markdown("### ⚙️ Controls")
    top_k = st.slider("Top-K Similar Images", 1, 10, 5)

    st.markdown("---")
    st.markdown("### 📊 Dataset Info")
    st.markdown(f"""
    <div class="metric-box" style="margin-bottom:0.6rem;">
        <div class="label">Indexed Images</div>
        <div class="value cyan">{len(images):,}</div>
    </div>
    <div class="metric-box">
        <div class="label">Feature Dimension</div>
        <div class="value violet">{features.shape[1] if len(features.shape) > 1 else "—"}</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("""
    <span style="font-family:'JetBrains Mono',monospace; font-size:0.78rem; color:#9aa5c4;">
    MODEL &nbsp;<b style="color:#eaf0ff;">ResNet50</b><br>
    WEIGHTS &nbsp;<b style="color:#eaf0ff;">ImageNet</b><br>
    METRIC &nbsp;<b style="color:#eaf0ff;">Cosine Similarity</b>
    </span>
    """, unsafe_allow_html=True)

# =========================
# UPLOAD SECTION
# =========================
st.markdown('<div class="section-title"><span class="dot"></span>Upload a Query Image</div>', unsafe_allow_html=True)
uploaded = st.file_uploader(
    "Drop an image here or click to browse",
    type=["jpg", "jpeg", "png"],
    label_visibility="collapsed",
)

# =========================
# IMAGE RETRIEVAL
# =========================
if uploaded is not None:
    left, right = st.columns([1, 2])

    with left:
        st.markdown('<div class="section-title"><span class="dot"></span>Query Image</div>', unsafe_allow_html=True)
        query_img = Image.open(uploaded).convert("RGB")
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        st.image(query_img, use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)

    with right:
        retrieve_bar = st.progress(0)
        retrieve_text = st.empty()

        retrieve_text.text("Preprocessing query image...")
        retrieve_bar.progress(25)
        time.sleep(0.3)

        img_resized = query_img.resize((224, 224))
        img_array = preprocess_input(
            np.expand_dims(np.array(img_resized), axis=0)
        )

        retrieve_text.text("Extracting deep features...")
        retrieve_bar.progress(50)
        query_feature = model.predict(img_array, verbose=0).flatten()
        time.sleep(0.3)

        retrieve_text.text("Computing similarity scores...")
        retrieve_bar.progress(75)
        similarities = cosine_similarity(
            [query_feature], features
        )[0]

        top_indices = similarities.argsort()[-top_k:][::-1]
        time.sleep(0.3)

        retrieve_bar.progress(100)
        retrieve_text.text("Done ✅")
        time.sleep(0.4)

        retrieve_bar.empty()
        retrieve_text.empty()

        avg_sim = float(np.mean(similarities[top_indices]))
        best_sim = float(similarities[top_indices[0]])

        st.markdown('<div class="section-title"><span class="dot"></span>Match Summary</div>', unsafe_allow_html=True)
        m1, m2, m3 = st.columns(3)
        m1.markdown(f'<div class="metric-box"><div class="label">Best Match</div><div class="value cyan">{best_sim:.2%}</div></div>', unsafe_allow_html=True)
        m2.markdown(f'<div class="metric-box"><div class="label">Avg (Top-K)</div><div class="value violet">{avg_sim:.2%}</div></div>', unsafe_allow_html=True)
        m3.markdown(f'<div class="metric-box"><div class="label">Results Returned</div><div class="value pink">{top_k}</div></div>', unsafe_allow_html=True)

    # =========================
    # DISPLAY RESULTS
    # =========================
    st.markdown(
        f'<div class="section-title"><span class="dot"></span>Retrieved Similar Images'
        f'<span class="tag">TOP-{top_k} · RANKED BY COSINE SIMILARITY</span></div>',
        unsafe_allow_html=True,
    )

    medal = {0: ("🥇", "gold"), 1: ("🥈", "silver"), 2: ("🥉", "bronze")}
    cols = st.columns(top_k)
    for i, idx in enumerate(top_indices):
        with cols[i]:
            icon, cls = medal.get(i, ("◆", ""))
            st.markdown('<div class="result-card">', unsafe_allow_html=True)
            st.markdown(f'<div class="rank-tag {cls}">{icon} RANK #{i+1}</div>', unsafe_allow_html=True)
            st.image(images[idx], use_container_width=True)
            st.markdown(
                f'<span class="similarity-badge">{similarities[idx]:.2%}</span>',
                unsafe_allow_html=True,
            )
            st.markdown('</div>', unsafe_allow_html=True)

else:
    st.markdown("""
    <div class="glass-card" style="text-align:center; padding: 2.2rem;">
        <div style="font-size:2rem;">⬆️</div>
        <div style="color:#eaf0ff; font-weight:600; margin-top:0.4rem;">Waiting for an image</div>
        <div style="color:#9aa5c4; font-size:0.9rem; margin-top:0.2rem;">
            Upload a JPG or PNG above to run retrieval against the indexed dataset.
        </div>
    </div>
    """, unsafe_allow_html=True)
