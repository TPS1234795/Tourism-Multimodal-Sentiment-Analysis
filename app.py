import os
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
import streamlit as st
import torch
from PIL import Image
from scipy.sparse import hstack
from torchvision import models

ROOT = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(ROOT, "saved_models", "final_multimodal_model.pkl")
VECTORIZER_PATH = os.path.join(ROOT, "saved_models", "final_multimodal_tfidf.pkl")

st.set_page_config(
    page_title="Tourism Sentiment AI",
    page_icon="🌍",
    layout="wide",
    initial_sidebar_state="collapsed",
)


def html(s: str):
    """Render HTML safely (strip indentation so Markdown never treats it as code)."""
    st.markdown("".join(line.strip() for line in s.splitlines()), unsafe_allow_html=True)


# ----------------------------------------------------------------------------
# Styling
# ----------------------------------------------------------------------------
st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"], .stApp { font-family: 'Inter', sans-serif; }
.stApp {
    background:
        radial-gradient(900px 500px at 8% -10%, rgba(99,102,241,.28), transparent 60%),
        radial-gradient(800px 500px at 95% 0%, rgba(20,184,166,.22), transparent 55%),
        #0b1020;
    color: #e5e7eb;
}
#MainMenu, footer, header[data-testid="stHeader"] { visibility: hidden; height: 0; }
.block-container { max-width: 1200px; padding-top: 1.4rem; margin: 0 auto; }

/* ---------- Hero ---------- */
.hero {
    position: relative; overflow: hidden;
    padding: 2.8rem 2.2rem; border-radius: 26px; text-align: center;
    background: linear-gradient(120deg, #4f46e5, #0ea5e9, #14b8a6, #4f46e5);
    background-size: 300% 300%; animation: flow 14s ease infinite;
    box-shadow: 0 20px 50px rgba(79,70,229,.35);
}
.hero::after {
    content: ""; position: absolute; inset: 0;
    background: radial-gradient(circle at 80% 10%, rgba(255,255,255,.22), transparent 40%);
}
.hero > * { position: relative; z-index: 1; }
.hero .badge {
    display: inline-block; padding: .3rem .9rem; border-radius: 999px;
    background: rgba(255,255,255,.18); font-size: .78rem; font-weight: 600;
    letter-spacing: .08em; text-transform: uppercase; color: #fff;
}
.hero h1 { font-size: 2.7rem; font-weight: 800; margin: .9rem 0 .5rem; color: #fff; letter-spacing: -.02em; }
.hero p { font-size: 1.05rem; color: rgba(255,255,255,.9); margin: 0 auto; max-width: 640px; }
@keyframes flow { 0%{background-position:0% 50%} 50%{background-position:100% 50%} 100%{background-position:0% 50%} }

/* ---------- Stat cards ---------- */
.stats { display: grid; grid-template-columns: repeat(4, 1fr); gap: 14px; margin: 1.3rem 0 1.6rem; }
.stat {
    background: rgba(255,255,255,.04); border: 1px solid rgba(255,255,255,.09);
    border-radius: 18px; padding: 1rem 1.1rem; backdrop-filter: blur(8px);
}
.stat .k { font-size: .72rem; color: #94a3b8; text-transform: uppercase; letter-spacing: .09em; font-weight: 600; }
.stat .v { font-size: 1.25rem; font-weight: 700; margin-top: .25rem; color: #f8fafc; }
@media (max-width: 800px) { .stats { grid-template-columns: repeat(2, 1fr); } }

/* ---------- Cards (st.container(border=True)) ---------- */
div[data-testid="stVerticalBlockBorderWrapper"] {
    background: rgba(255,255,255,.035);
    border: 1px solid rgba(255,255,255,.09) !important;
    border-radius: 22px; padding: .6rem .6rem;
    box-shadow: 0 10px 30px rgba(0,0,0,.25);
}
.card-title { font-size: 1.05rem; font-weight: 700; color: #f8fafc; margin-bottom: .1rem; }
.card-sub { font-size: .82rem; color: #94a3b8; margin-bottom: .7rem; }

/* ---------- Inputs ---------- */
.stTextArea textarea {
    background: rgba(15,23,42,.7) !important; color: #e5e7eb !important;
    border: 1px solid rgba(255,255,255,.12) !important; border-radius: 14px !important;
    font-size: .98rem; line-height: 1.55;
}
.stTextArea textarea:focus { border-color: #6366f1 !important; box-shadow: 0 0 0 3px rgba(99,102,241,.25) !important; }
[data-testid="stFileUploaderDropzone"] {
    background: rgba(15,23,42,.55); border: 1.5px dashed rgba(129,140,248,.55); border-radius: 14px;
}

/* ---------- Buttons ---------- */
.stButton > button { border-radius: 12px; font-weight: 600; transition: all .18s ease; }
.stButton > button[kind="secondary"] {
    background: rgba(255,255,255,.05); border: 1px solid rgba(255,255,255,.14); color: #e2e8f0;
}
.stButton > button[kind="secondary"]:hover { border-color: #818cf8; color: #fff; transform: translateY(-1px); }
.stButton > button[kind="primary"] {
    border: none; color: #fff; padding: .8rem 1rem; font-size: 1.02rem;
    background: linear-gradient(135deg, #6366f1, #8b5cf6, #0ea5e9);
    box-shadow: 0 10px 24px rgba(99,102,241,.4);
}
.stButton > button[kind="primary"]:hover { transform: translateY(-2px); box-shadow: 0 14px 30px rgba(99,102,241,.55); }

/* ---------- Result ---------- */
.result {
    display: flex; align-items: center; gap: 1.4rem; padding: 1.4rem 1.5rem;
    border-radius: 20px; animation: pop .5s ease;
    border: 1px solid rgba(255,255,255,.12);
}
.result.positive { background: linear-gradient(135deg, rgba(34,197,94,.22), rgba(16,185,129,.06)); }
.result.negative { background: linear-gradient(135deg, rgba(239,68,68,.24), rgba(249,115,22,.07)); }
.result.neutral  { background: linear-gradient(135deg, rgba(100,116,139,.28), rgba(148,163,184,.07)); }
.result .emoji { font-size: 3.2rem; }
.result .label { font-size: 1.6rem; font-weight: 800; color: #f8fafc; line-height: 1.15; }
.result .meta { font-size: .85rem; color: #cbd5e1; margin-top: .25rem; }
.ring {
    --p: 0; --c: #22c55e; margin-left: auto; flex-shrink: 0;
    width: 104px; height: 104px; border-radius: 50%; position: relative; display: grid; place-items: center;
    background: conic-gradient(var(--c) calc(var(--p) * 1%), rgba(255,255,255,.12) 0);
}
.ring::before { content: ""; position: absolute; inset: 9px; border-radius: 50%; background: #121a30; }
.ring span { position: relative; font-weight: 800; font-size: 1.25rem; color: #f8fafc; }
@keyframes pop { 0%{transform:translateY(8px) scale(.97);opacity:0} 100%{transform:none;opacity:1} }

.bar { margin: .65rem 0; }
.bar .row { display: flex; justify-content: space-between; font-size: .86rem; font-weight: 600; color: #e2e8f0; margin-bottom: .3rem; }
.bar .bg { height: 9px; border-radius: 999px; background: rgba(255,255,255,.1); overflow: hidden; }
.bar .fill { height: 100%; border-radius: 999px; }

.chip {
    display: inline-block; padding: .28rem .75rem; margin: .2rem .3rem .2rem 0; border-radius: 999px;
    font-size: .8rem; font-weight: 600; color: #c7d2fe;
    background: rgba(99,102,241,.16); border: 1px solid rgba(129,140,248,.35);
}
.empty {
    text-align: center; padding: 3.2rem 1rem; color: #94a3b8;
    border: 1.5px dashed rgba(255,255,255,.16); border-radius: 20px;
}
.empty .big { font-size: 3rem; }
.empty b { color: #e2e8f0; }
.how { display: grid; grid-template-columns: repeat(4, 1fr); gap: 14px; margin-top: 1.4rem; }
.how .step { background: rgba(255,255,255,.035); border: 1px solid rgba(255,255,255,.08); border-radius: 16px; padding: 1rem; }
.how .n { color: #818cf8; font-weight: 800; font-size: .8rem; letter-spacing: .1em; }
.how .t { font-weight: 700; color: #f1f5f9; margin: .2rem 0; }
.how .d { color: #94a3b8; font-size: .82rem; }
@media (max-width: 800px) { .how { grid-template-columns: repeat(2, 1fr); } }
.footer { text-align: center; color: #64748b; font-size: .8rem; margin: 2rem 0 .5rem; }
</style>
""",
    unsafe_allow_html=True,
)


# ----------------------------------------------------------------------------
# Model
# ----------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading models...")
def load_model():
    model = joblib.load(MODEL_PATH)
    vectorizer = joblib.load(VECTORIZER_PATH)

    weights = models.ResNet50_Weights.DEFAULT
    resnet = models.resnet50(weights=weights)
    resnet.fc = torch.nn.Identity()
    resnet.eval()
    return model, vectorizer, resnet, weights.transforms()


model, vectorizer, resnet, image_transform = load_model()

META = {
    "positive": {"emoji": "😊", "label": "Positive", "css": "positive", "color": "#22c55e"},
    "negative": {"emoji": "😞", "label": "Negative", "css": "negative", "color": "#ef4444"},
    "neutral": {"emoji": "😐", "label": "Neutral", "css": "neutral", "color": "#94a3b8"},
}
SAMPLES = {
    "😊 Happy stay": "The hotel was beautiful, the staff were friendly and the view from the room was breathtaking. Highly recommend!",
    "😞 Bad trip": "Terrible experience. The room was dirty, the food was cold and the staff were rude. Never coming back.",
    "😐 Average": "The place was okay. Nothing special, but nothing terrible either. Decent for the price.",
}

st.session_state.setdefault("review_text", "")
st.session_state.setdefault("history", [])
st.session_state.setdefault("last", None)


def set_sample(text):
    st.session_state.review_text = text


def top_terms(text_features, k=8):
    try:
        names = vectorizer.get_feature_names_out()
        coo = text_features.tocoo()
        pairs = sorted(zip(coo.data, coo.col), reverse=True)[:k]
        return [str(names[c]) for _, c in pairs]
    except Exception:
        return []


# ----------------------------------------------------------------------------
# Hero + stats
# ----------------------------------------------------------------------------
html(
    """
    <div class="hero">
        <span class="badge">AI · Multimodal NLP + Vision</span>
        <h1>🌍 Tourism Sentiment Analysis</h1>
        <p>Understand how travellers really feel by combining the words they write with the photos they share.</p>
    </div>
    """
)

n_done = len(st.session_state.history)
html(
    f"""
    <div class="stats">
        <div class="stat"><div class="k">Text Encoder</div><div class="v">TF-IDF</div></div>
        <div class="stat"><div class="k">Image Encoder</div><div class="v">ResNet50 · 2048-d</div></div>
        <div class="stat"><div class="k">Input Mode</div><div class="v">Text + Image</div></div>
        <div class="stat"><div class="k">Analyses This Session</div><div class="v">{n_done}</div></div>
    </div>
    """
)

# ----------------------------------------------------------------------------
# Main two-column layout
# ----------------------------------------------------------------------------
left, right = st.columns([1.1, 1], gap="large")

with left:
    with st.container(border=True):
        html('<div class="card-title">✍️ Write a Review</div><div class="card-sub">Type your own or start with a sample.</div>')

        cols = st.columns(len(SAMPLES))
        for col, (name, text) in zip(cols, SAMPLES.items()):
            col.button(name, on_click=set_sample, args=(text,), use_container_width=True)

        review = st.text_area(
            "Review",
            key="review_text",
            height=170,
            placeholder="Example: The hotel was beautiful, the staff were friendly...",
            label_visibility="collapsed",
        )
        st.caption(f"{len(review.split())} words · {len(review)} characters")

        html('<div class="card-title">🖼️ Add a Photo <span style="color:#94a3b8;font-weight:500;font-size:.8rem">(optional)</span></div>')
        uploaded_image = st.file_uploader(
            "Image", type=["jpg", "jpeg", "png"], label_visibility="collapsed"
        )
        if uploaded_image is not None:
            st.image(Image.open(uploaded_image).convert("RGB"), use_container_width=True)

        analyze = st.button("🚀 Analyze Sentiment", type="primary", use_container_width=True)

# ----------------------------------------------------------------------------
# Prediction
# ----------------------------------------------------------------------------
if analyze:
    if not review.strip():
        st.toast("Please enter a review first.", icon="⚠️")
    else:
        try:
            with st.spinner("Analyzing..."):
                text_features = vectorizer.transform([review])

                if uploaded_image is not None:
                    uploaded_image.seek(0)
                    image = Image.open(uploaded_image).convert("RGB")
                    tensor = image_transform(image).unsqueeze(0)
                    with torch.no_grad():
                        img_feat = resnet(tensor).numpy()
                    img_feat = img_feat / (np.linalg.norm(img_feat, axis=1, keepdims=True) + 1e-12)
                    mode = "Text + Image"
                else:
                    img_feat = np.zeros((1, 2048))  # zero vector when no image
                    mode = "Text only"

                combined = hstack([text_features, img_feat]).tocsr()
                pred = str(model.predict(combined)[0])

                probs = None
                if hasattr(model, "predict_proba"):
                    probs = model.predict_proba(combined)[0]

            st.session_state.last = {
                "pred": pred,
                "mode": mode,
                "probs": probs,
                "classes": [str(c) for c in getattr(model, "classes_", [])],
                "terms": top_terms(text_features),
            }
            conf = float(probs.max() * 100) if probs is not None else None
            st.session_state.history.insert(
                0,
                {
                    "Time": datetime.now().strftime("%H:%M:%S"),
                    "Review": review[:80] + ("…" if len(review) > 80 else ""),
                    "Sentiment": pred.capitalize(),
                    "Confidence %": round(conf, 1) if conf is not None else None,
                    "Mode": mode,
                },
            )
        except Exception as e:
            st.error(f"Prediction error: {e}")

# ----------------------------------------------------------------------------
# Results panel
# ----------------------------------------------------------------------------
with right:
    with st.container(border=True):
        tab_res, tab_hist = st.tabs(["📊 Result", "🕘 History"])

        with tab_res:
            res = st.session_state.last
            if res is None:
                html(
                    """
                    <div class="empty">
                        <div class="big">🧭</div>
                        <p><b>Your prediction will appear here</b></p>
                        <p style="font-size:.85rem">Enter a review and press Analyze Sentiment.</p>
                    </div>
                    """
                )
            else:
                m = META.get(res["pred"].lower(), META["neutral"])
                probs = res["probs"]
                conf = float(probs.max() * 100) if probs is not None else None
                ring = (
                    f'<div class="ring" style="--p:{conf:.1f};--c:{m["color"]}"><span>{conf:.0f}%</span></div>'
                    if conf is not None
                    else ""
                )
                html(
                    f"""
                    <div class="result {m['css']}">
                        <div class="emoji">{m['emoji']}</div>
                        <div>
                            <div class="label">{m['label']} Sentiment</div>
                            <div class="meta">Input: {res['mode']}</div>
                        </div>
                        {ring}
                    </div>
                    """
                )

                if probs is not None:
                    html('<div class="card-title" style="margin-top:1.2rem">Confidence breakdown</div>')
                    bars = ""
                    for i in np.argsort(probs)[::-1]:
                        cm = META.get(res["classes"][i].lower(), META["neutral"])
                        pct = probs[i] * 100
                        bars += (
                            f'<div class="bar"><div class="row"><span>{cm["emoji"]} {cm["label"]}</span>'
                            f'<span>{pct:.1f}%</span></div><div class="bg">'
                            f'<div class="fill" style="width:{pct:.1f}%;background:{cm["color"]}"></div></div></div>'
                        )
                    html(bars)

                if res["terms"]:
                    html('<div class="card-title" style="margin-top:1.2rem">Key terms detected</div>')
                    html("".join(f'<span class="chip">{t}</span>' for t in res["terms"]))

        with tab_hist:
            hist = st.session_state.history
            if not hist:
                html('<div class="empty"><div class="big">🗂️</div><p>No analyses yet.</p></div>')
            else:
                df = pd.DataFrame(hist)
                st.dataframe(df, use_container_width=True, hide_index=True)
                c1, c2 = st.columns(2)
                c1.download_button(
                    "⬇️ Download CSV",
                    df.to_csv(index=False).encode("utf-8"),
                    "sentiment_history.csv",
                    "text/csv",
                    use_container_width=True,
                )
                if c2.button("🗑️ Clear history", use_container_width=True):
                    st.session_state.history = []
                    st.session_state.last = None
                    st.rerun()

# ----------------------------------------------------------------------------
# How it works + footer
# ----------------------------------------------------------------------------
html(
    """
    <div class="how">
        <div class="step"><div class="n">STEP 01</div><div class="t">Write</div><div class="d">Enter a tourist review or pick a sample.</div></div>
        <div class="step"><div class="n">STEP 02</div><div class="t">Add a photo</div><div class="d">Optional image adds visual context.</div></div>
        <div class="step"><div class="n">STEP 03</div><div class="t">Analyze</div><div class="d">TF-IDF and ResNet50 features are fused.</div></div>
        <div class="step"><div class="n">STEP 04</div><div class="t">Review</div><div class="d">See sentiment, confidence and key terms.</div></div>
    </div>
    <div class="footer">Built with Streamlit · scikit-learn · PyTorch</div>
    """
)