"""
Rock-Paper-Scissors classifier – Streamlit app
Lab Assignment 3 · Tarik Omer (UID 56922)

Serves the recommended model from the comparison: EfficientNetB0 (ImageNet) fine-tuned
on the TensorFlow Datasets Rock-Paper-Scissors dataset.
"""
import io
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

st.set_page_config(page_title="Rock-Paper-Scissors · EfficientNetB0", page_icon="✊", layout="wide")

IMG = 224
MODEL_DIR = Path(__file__).parent / "model"
WEIGHTS = MODEL_DIR / "rps_efficientnetb0_fp16.npz"
EMOJI = {"rock": "✊", "paper": "✋", "scissors": "✌️"}


def assemble_weights() -> None:
    """The weights file is stored in parts (GitHub web-upload size limit); join them on first start."""
    parts = sorted(MODEL_DIR.glob("rps_efficientnetb0_fp16.npz.part*"))
    if not WEIGHTS.exists() and parts:
        WEIGHTS.write_bytes(b"".join(p.read_bytes() for p in parts))


@st.cache_resource(show_spinner="Loading the fine-tuned EfficientNetB0…")
def load_model():
    import keras
    from keras import layers
    from keras.applications import EfficientNetB0

    assemble_weights()
    base = EfficientNetB0(include_top=False, weights=None, input_shape=(IMG, IMG, 3))
    inp = keras.Input((IMG, IMG, 3))
    x = base(inp, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)
    out = layers.Dense(3, activation="softmax")(x)
    model = keras.Model(inp, out, name="EfficientNetB0")
    data = np.load(WEIGHTS)
    model.set_weights([data[f"arr_{i}"].astype("float32") for i in range(len(data.files))])
    model.predict(np.zeros((1, IMG, IMG, 3), "float32"), verbose=0)  # warm-up
    return model


info = json.loads((MODEL_DIR / "rps_model_info.json").read_text())
CLASSES = info["classes"]
model = load_model()

# ---------------- Sidebar ----------------
st.sidebar.header("ℹ️ About the model")
st.sidebar.markdown(
    f"""**Model:** EfficientNetB0 (ImageNet), fine-tuned
**Dataset:** Rock-Paper-Scissors (TFDS, CC BY 2.0)
**Input:** 224 × 224 RGB
**Test accuracy:** {info['test_accuracy']:.1%}
**Test macro F1:** {info['test_macro_f1']:.3f}"""
)
min_conf = st.sidebar.slider("Warn if confidence is below", 0.30, 0.95, 0.60, 0.05)
st.sidebar.caption("Lab Assignment 3 · Tarik Omer (UID 56922)")

# ---------------- Main ----------------
st.title("✊✋✌️ Rock-Paper-Scissors Classifier")
st.write("Upload a photo of a hand showing **rock**, **paper** or **scissors**. "
         "The fine-tuned EfficientNetB0 predicts the gesture and shows its confidence for every class.")

uploaded = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png", "bmp", "webp"])
if uploaded is None:
    st.info("👆 Upload an image to start. Plain backgrounds work best, like the training images.")
    st.stop()

image = Image.open(uploaded).convert("RGB")
x = np.asarray(image.resize((IMG, IMG), Image.BILINEAR), dtype="float32")[None]  # EfficientNet preprocess = identity

t0 = time.perf_counter()
probs = model.predict(x, verbose=0)[0]
elapsed_ms = (time.perf_counter() - t0) * 1000

k = int(probs.argmax())
label, conf = CLASSES[k], float(probs[k])

col1, col2 = st.columns([1, 1])
with col1:
    st.subheader("Uploaded image")
    st.image(image, width="stretch")
with col2:
    st.subheader("Prediction")
    st.markdown(f"## {EMOJI.get(label, '')} **{label.upper()}**")
    m1, m2 = st.columns(2)
    m1.metric("Confidence", f"{conf:.1%}")
    m2.metric("Inference time", f"{elapsed_ms:.0f} ms")
    if conf < min_conf:
        st.warning("Low confidence. The image may not show a clear rock, paper or scissors gesture.")
    df = pd.DataFrame({"Class": CLASSES, "Probability": probs.round(4)}).set_index("Class")
    st.bar_chart(df)
    st.dataframe(df.style.format("{:.2%}"), width="stretch")

report = f"Prediction: {label} ({conf:.2%})\n" + "\n".join(f"{c}: {p:.4f}" for c, p in zip(CLASSES, probs))
st.download_button("⬇️ Download prediction", report, file_name=f"prediction_{Path(uploaded.name).stem}.txt")
