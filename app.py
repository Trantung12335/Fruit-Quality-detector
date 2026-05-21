"""
app.py — Banana Quality Classifier with Active Learning
========================================================
Flow:
  1. Upload image → model predicts
  2. If wrong → user picks correct label → image saved to corrections/
  3. Model retrains (incremental fine-tune) on ALL corrections
  4. Re-tests on the same image → shows new result
"""

import os
import shutil
import time
import numpy as np
import streamlit as st
import streamlit.components.v1 as components
from PIL import Image, ImageOps
import tensorflow as tf
from tensorflow.keras.layers import DepthwiseConv2D as _BaseDW

# ── Register FixedDW at module level so Keras can find it on load/save ────────
@tf.keras.utils.register_keras_serializable(package="Custom")
class FixedDW(_BaseDW):
    def __init__(self, *args, **kwargs):
        kwargs.pop("groups", None)
        super().__init__(*args, **kwargs)

CUSTOM_OBJECTS = {"DepthwiseConv2D": FixedDW, "FixedDW": FixedDW}

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Banana Quality Classifier",
    page_icon="🍌",
    layout="centered",
)

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@300;400;500;600&display=swap');
    html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
    .block-container { max-width: 900px; padding-top: 2rem; }
    #MainMenu, footer, header { visibility: hidden; }

    .hero { text-align:center; padding:1.5rem 0 .5rem; }
    .hero h1 { font-size:2rem; font-weight:600; color:#0f172a; margin:0 0 8px; }
    .hero p  { color:#64748b; font-size:1rem; margin:0; }

    .steps { display:flex; gap:8px; margin-top:.5rem; }
    .step  { flex:1; background:#f8fafc; border:1px solid #e2e8f0;
             border-radius:10px; padding:.875rem .9rem; }
    .step .sn { width:22px; height:22px; background:#0f172a; color:#fff;
        border-radius:999px; font-size:11px; font-weight:600;
        display:flex; align-items:center; justify-content:center; margin-bottom:6px; }
    .step .st { font-size:.8rem; font-weight:600; color:#0f172a; }
    .step .sd { font-size:.75rem; color:#64748b; margin-top:2px; line-height:1.4; }

    .retrain-box { background:#fafafa; border:1.5px solid #e2e8f0;
        border-radius:14px; padding:1.25rem 1.5rem; margin-top:1rem; }
    .retrain-title { font-size:.95rem; font-weight:600; color:#0f172a; margin-bottom:.5rem; }
    .retrain-sub   { font-size:.8rem; color:#64748b; margin-bottom:1rem; }
</style>
""", unsafe_allow_html=True)

# ── Constants ─────────────────────────────────────────────────────────────────
MODEL_PATH       = "banana_model.h5"
LABELS_PATH      = "labels.txt"
CORRECTIONS_DIR  = "corrections"   # saved correction images go here
RETRAIN_EPOCHS   = 5               # short fine-tune per correction session

# ── Dynamic LABEL_META: matches any label format from labels.txt ─────────────
# Keywords detected in label name → style applied
_LABEL_PRESETS = [
    {
        "keywords": ["good", "ripe", "fresh"],
        "emoji": "✅", "bar": "#16a34a",
        "bg": "#f0fdf4", "border": "#86efac", "color": "#14532d",
        "sub": "High quality — ready for distribution",
        "rec": "This banana passed quality inspection. Ready to eat or ship.",
    },
    {
        "keywords": ["acceptable", "moderate", "ok", "fair"],
        "emoji": "🟡", "bar": "#ca8a04",
        "bg": "#fefce8", "border": "#fde047", "color": "#713f12",
        "sub": "Acceptable quality — minor blemishes",
        "rec": "Some blemishes but still safe to eat. Best consumed soon.",
    },
    {
        "keywords": ["bad", "rotten", "overripe", "over", "poor", "spoil"],
        "emoji": "❌", "bar": "#dc2626",
        "bg": "#fff1f2", "border": "#fca5a5", "color": "#7f1d1d",
        "sub": "Poor quality — should be removed",
        "rec": "Failed quality inspection. May be overripe, bruised, or rotten.",
    },
]

DEFAULT_META = {
    "emoji": "❓", "bar": "#94a3b8",
    "bg": "#f8fafc", "border": "#cbd5e1", "color": "#334155",
    "sub": "Unknown class", "rec": "Try a clearer photo.",
}

def get_label_meta(label: str) -> dict:
    """Auto-match any label string to a style preset using keyword detection."""
    lower = label.lower().replace("_", " ").replace("-", " ")
    for preset in _LABEL_PRESETS:
        if any(kw in lower for kw in preset["keywords"]):
            return preset
    return DEFAULT_META

# Build LABEL_META dynamically — call get_label_meta(label) at runtime
LABEL_META = {}  # populated after labels are loaded

# ── Helpers ───────────────────────────────────────────────────────────────────
def read_labels(path=LABELS_PATH):
    with open(path) as f:
        lines = f.read().strip().splitlines()
    return [l.split(" ", 1)[1] if " " in l else l for l in lines]

@st.cache_resource
def load_model():
    return tf.keras.models.load_model(
        MODEL_PATH, compile=False,
        custom_objects=CUSTOM_OBJECTS,
    )

def preprocess(img: Image.Image) -> np.ndarray:
    img_rgb = img.convert("RGB")
    img_r   = ImageOps.fit(img_rgb, (224, 224), Image.Resampling.LANCZOS)
    arr     = np.asarray(img_r, dtype=np.float32) / 255.0
    return np.expand_dims(arr, axis=0)

def apply_temperature(preds: np.ndarray, temperature: float = 3.5) -> np.ndarray:
    """
    Temperature Scaling + Hard Cap:
      Step 1 — Temperature scaling softens extreme probabilities
      Step 2 — Hard cap prevents any single class exceeding 92%
               so model never shows 100% in the UI
    """
    # Step 1: recover approximate logits then scale
    eps    = 1e-9
    logits = np.log(np.clip(preds, eps, 1.0 - eps))
    scaled = logits / temperature
    scaled -= scaled.max()
    exp    = np.exp(scaled)
    result = exp / exp.sum()

    # Step 2: hard cap — no class can exceed 92%
    MAX_CONF = 0.92
    if result.max() > MAX_CONF:
        top_idx  = result.argmax()
        excess   = result[top_idx] - MAX_CONF
        result[top_idx] = MAX_CONF
        # redistribute excess evenly to other classes
        n_others = len(result) - 1
        for i in range(len(result)):
            if i != top_idx:
                result[i] += excess / n_others

    return result

def run_predict(model, labels, img: Image.Image, temperature: float = 2.5):
    arr        = preprocess(img)
    raw_preds  = model.predict(arr, verbose=0)[0]
    # Apply temperature scaling to reduce overconfidence
    soft_preds = apply_temperature(raw_preds, temperature)
    results    = {labels[i]: float(soft_preds[i]) for i in range(len(labels))}
    top_label  = max(results, key=results.get)
    return top_label, results[top_label], results

def result_card_html(top_label, all_preds):
    meta = get_label_meta(top_label)
    bars = ""
    for lbl, prob in sorted(all_preds.items(), key=lambda x: -x[1]):
        m   = get_label_meta(lbl)
        pct = round(prob * 100, 1)
        bars += f"""
        <div style="display:flex;align-items:center;gap:10px;
                    margin-bottom:8px;font-size:13px;font-family:sans-serif;">
            <span style="min-width:130px;">{lbl}</span>
            <div style="flex:1;background:rgba(0,0,0,.1);border-radius:999px;height:10px;">
                <div style="width:{pct}%;height:10px;border-radius:999px;
                            background:{m['bar']};"></div>
            </div>
            <span style="min-width:46px;text-align:right;font-weight:600;
                         color:{m['bar']};">{pct}%</span>
        </div>"""
    return f"""
    <div style="border-radius:14px;padding:1.25rem 1.5rem;
                border:1.5px solid {meta['border']};
                background:{meta['bg']};color:{meta['color']};
                font-family:'DM Sans',sans-serif;">
        <div style="font-size:1.4rem;font-weight:600;margin:0 0 4px;">
            {meta['emoji']} {top_label}
        </div>
        <div style="font-size:.875rem;opacity:.75;margin:0 0 16px;">{meta['sub']}</div>
        {bars}
        <div style="margin-top:14px;background:rgba(255,255,255,.55);
                    border-radius:10px;padding:.875rem 1rem;
                    border:1px solid rgba(0,0,0,.07);font-size:.875rem;line-height:1.6;">
            💡 {meta['rec']}
        </div>
    </div>"""

def save_correction(img: Image.Image, correct_label: str):
    """Save corrected image to corrections/<label>/ folder."""
    label_dir = os.path.join(CORRECTIONS_DIR, correct_label)
    os.makedirs(label_dir, exist_ok=True)
    fname = f"correction_{int(time.time()*1000)}.jpg"
    img.convert("RGB").save(os.path.join(label_dir, fname))
    return os.path.join(label_dir, fname)

def count_corrections():
    """Count total correction images saved."""
    total = 0
    if not os.path.exists(CORRECTIONS_DIR):
        return 0
    for label_dir in os.listdir(CORRECTIONS_DIR):
        path = os.path.join(CORRECTIONS_DIR, label_dir)
        if os.path.isdir(path):
            total += len([f for f in os.listdir(path) if f.endswith(".jpg")])
    return total

def retrain_with_corrections(model, labels):
    """
    Incremental fine-tune: load all correction images → retrain top layers.
    Returns updated model.
    """
    import tensorflow as tf
    from tensorflow.keras.preprocessing.image import ImageDataGenerator

    if not os.path.exists(CORRECTIONS_DIR):
        return model, "No corrections found."

    # Check each label folder has at least 1 image
    found_labels = [
        d for d in os.listdir(CORRECTIONS_DIR)
        if os.path.isdir(os.path.join(CORRECTIONS_DIR, d))
        and len(os.listdir(os.path.join(CORRECTIONS_DIR, d))) > 0
    ]
    if len(found_labels) < 2:
        return model, f"Need corrections for at least 2 classes. Found: {found_labels}"

    total = count_corrections()

    # Data generator for corrections folder
    datagen = ImageDataGenerator(
        rescale=1./255,
        rotation_range=15,
        horizontal_flip=True,
        zoom_range=0.1,
        brightness_range=[0.85, 1.15],
    )

    gen = datagen.flow_from_directory(
        CORRECTIONS_DIR,
        target_size=(224, 224),
        batch_size=max(1, min(8, total)),
        class_mode="categorical",
        shuffle=True,
    )

    if gen.num_classes < 2:
        return model, "Not enough classes in corrections yet."

    # Unfreeze top 20 layers for fine-tuning
    base = model.layers[1]  # MobileNetV2 base
    base.trainable = True
    for layer in base.layers[:-20]:
        layer.trainable = False

    model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-5),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )

    model.fit(gen, epochs=RETRAIN_EPOCHS, verbose=0)

    # Save WEIGHTS ONLY — avoids FixedDW class name being embedded in model config
    model.save_weights("banana_model.weights.h5")

    return model, f"Retrained on {total} correction(s) — {RETRAIN_EPOCHS} epochs."

# ── Hero ──────────────────────────────────────────────────────────────────────
# Sidebar settings
with st.sidebar:
    st.markdown("### ⚙️ Settings")
    temperature = st.slider(
        "Temperature Scaling",
        min_value=1.0, max_value=8.0, value=3.5, step=0.1,
        help="Higher = softer confidence. Reduces overconfident 100% predictions."
    )
    st.caption("T=1.0 → raw output | T=3.5 → recommended | T=8.0 → very soft")
    st.markdown("---")
    st.markdown("**Active Learning**")
    st.caption("Each correction saves the image and retrains the model automatically.")

st.markdown("""
<div class="hero">
    <div style="display:inline-block;background:#f0fdf4;border:1px solid #bbf7d0;
        color:#15803d;font-size:11px;font-weight:500;letter-spacing:.08em;
        text-transform:uppercase;border-radius:999px;padding:4px 14px;margin-bottom:12px;">
        🍌 Transfer Learning · Active Learning · MobileNetV2
    </div>
    <h1>Banana Quality Classifier</h1>
    <p>Upload a banana photo. Correct wrong predictions to improve the model.</p>
</div>
""", unsafe_allow_html=True)

# Correction counter in top-right
corr_count = count_corrections()
if corr_count > 0:
    st.markdown(f"""
    <div style="text-align:right;margin-top:-1rem;margin-bottom:.5rem;">
        <span style="background:#eff6ff;border:1px solid #bfdbfe;color:#1e40af;
            font-size:12px;font-weight:500;border-radius:999px;padding:3px 12px;">
            📚 {corr_count} correction(s) saved
        </span>
    </div>""", unsafe_allow_html=True)

st.markdown("---")

# ── Load model ────────────────────────────────────────────────────────────────
with st.spinner("Loading model…"):
    try:
        model    = load_model()
        labels   = read_labels()
        model_ok = True
    except Exception as e:
        model_ok = False
        st.error(f"❌ Cannot load model: {e}")
        st.info("Run **train.py** first to generate `banana_model.h5` and `labels.txt`")
        st.stop()

# Populate LABEL_META now that we have the real label names
for _lbl in labels:
    LABEL_META[_lbl] = get_label_meta(_lbl)

# ── Main layout ───────────────────────────────────────────────────────────────
col1, col2 = st.columns([1, 1], gap="large")

with col1:
    st.markdown("#### 📷 Upload Image")
    uploaded = st.file_uploader("", type=["jpg","jpeg","png","webp"],
                                label_visibility="collapsed")
    if uploaded:
        img = Image.open(uploaded)
        st.image(img, caption="Uploaded image", use_container_width=True)
        classify_btn = st.button("🔍 Classify", use_container_width=True, type="primary")
    else:
        st.info("Supported: JPG, PNG, WEBP")
        classify_btn = False

with col2:
    st.markdown("#### 📊 Classification Result")

    # ── Run prediction ────────────────────────────────────────────────────────
    if uploaded and classify_btn:
        with st.spinner("Running inference…"):
            top_label, top_conf, all_preds = run_predict(model, labels, img, temperature)
            # Store result + image for potential correction
            st.session_state["result"]    = (top_label, top_conf, all_preds)
            st.session_state["img"]       = img
            st.session_state["corrected"] = False
            st.session_state["retrained"] = False

    # ── Show result ───────────────────────────────────────────────────────────
    if "result" in st.session_state:
        top_label, top_conf, all_preds = st.session_state["result"]

        # Badge: original or re-tested
        if st.session_state.get("retrained"):
            st.markdown("""<div style="margin-bottom:6px;">
                <span style="background:#f0fdf4;border:1px solid #86efac;color:#15803d;
                font-size:11px;font-weight:600;border-radius:999px;padding:3px 10px;">
                ✨ Re-tested after retraining</span></div>""",
                unsafe_allow_html=True)

        components.html(result_card_html(top_label, all_preds), height=300)
        st.markdown(f"**Overall Confidence: {round(top_conf*100)}%**")
        st.progress(top_conf)

        # ── Active Learning — Correction UI ───────────────────────────────────
        if not st.session_state.get("corrected"):
            st.markdown("""
            <div class="retrain-box">
                <div class="retrain-title">🔁 Is this prediction wrong?</div>
                <div class="retrain-sub">
                    Select the correct label → the image will be saved and the
                    model will retrain → then re-test automatically.
                </div>
            </div>""", unsafe_allow_html=True)

            # Only show labels DIFFERENT from current prediction
            wrong_options = [l for l in labels if l != top_label]
            correct_label = st.selectbox(
                "Correct label:",
                options=wrong_options,
                key="correct_label_select",
            )

            retrain_btn = st.button(
                "💾 Save Correction & Retrain",
                use_container_width=True,
            )

            if retrain_btn:
                saved_img = st.session_state["img"]

                # Step 1 — Save correction image
                with st.spinner("💾 Saving correction image…"):
                    save_correction(saved_img, correct_label)

                # Step 2 — Retrain
                with st.spinner(f"🔄 Retraining on {count_corrections()} correction(s)… (~30 sec)"):
                    updated_model, msg = retrain_with_corrections(model, labels)
                    # Clear cached model so it reloads
                    load_model.clear()

                st.success(f"✅ {msg}")

                # Step 3 — Re-test using updated weights on the same base model
                with st.spinner("🔍 Re-testing on the same image…"):
                    fresh_model = tf.keras.models.load_model(
                        MODEL_PATH, compile=False,
                        custom_objects=CUSTOM_OBJECTS,
                    )
                    if os.path.exists("banana_model.weights.h5"):
                        fresh_model.load_weights("banana_model.weights.h5")
                    new_label, new_conf, new_preds = run_predict(
                        fresh_model, labels, saved_img, temperature
                    )

                # Update session state
                st.session_state["result"]    = (new_label, new_conf, new_preds)
                st.session_state["corrected"] = True
                st.session_state["retrained"] = True
                st.rerun()

        else:
            # Already corrected — show reset option
            st.markdown("""
            <div style="background:#f0fdf4;border:1px solid #86efac;border-radius:10px;
                padding:.875rem 1rem;margin-top:.75rem;font-size:.875rem;color:#14532d;">
                ✅ Correction applied. Model has been updated.
            </div>""", unsafe_allow_html=True)

            if st.button("🔄 Reset — Test another image", use_container_width=True):
                for k in ["result", "img", "corrected", "retrained"]:
                    st.session_state.pop(k, None)
                st.rerun()

    else:
        st.markdown("""
<div style="height:280px;display:flex;flex-direction:column;align-items:center;
justify-content:center;border:1.5px dashed #e2e8f0;border-radius:14px;color:#94a3b8">
    <div style="font-size:2.5rem">📊</div>
    <div style="margin-top:8px;font-size:.9rem">Results will appear here</div>
</div>""", unsafe_allow_html=True)

# ── Active Learning flow diagram ──────────────────────────────────────────────
st.markdown("---")
st.markdown("#### 🔁 Active Learning Loop")
st.markdown("""
<div class="steps">
    <div class="step">
        <div class="sn">1</div>
        <div class="st">Predict</div>
        <div class="sd">Model classifies the uploaded banana image</div>
    </div>
    <div class="step">
        <div class="sn">2</div>
        <div class="st">Correct</div>
        <div class="sd">If wrong, user picks the correct label</div>
    </div>
    <div class="step">
        <div class="sn">3</div>
        <div class="st">Save</div>
        <div class="sd">Image saved to corrections/ dataset folder</div>
    </div>
    <div class="step">
        <div class="sn">4</div>
        <div class="st">Retrain</div>
        <div class="sd">Model fine-tunes on ALL saved corrections (5 epochs)</div>
    </div>
    <div class="step">
        <div class="sn">5</div>
        <div class="st">Re-test</div>
        <div class="sd">Same image re-classified with updated model</div>
    </div>
</div>
<p style="text-align:center;margin-top:1.5rem;font-size:12px;color:#94a3b8">
    Active Learning · Model improves with every correction
</p>
""", unsafe_allow_html=True)