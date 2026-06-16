import streamlit as st
import torch
import torch.nn as nn
from torchvision import transforms, models
from PIL import Image
import cv2
import time
import base64

# -----------------------------
# Encode background image (bg.jpeg next to app.py)
# -----------------------------
BG_FILE = "bg.jpeg"

def get_bg_base64(file):
    with open(file, "rb") as f:
        return base64.b64encode(f.read()).decode()

bg_base64 = get_bg_base64(BG_FILE)

# -----------------------------
# Page config
# -----------------------------
st.set_page_config(
    page_title="Deepfake Guard – Face Detector",
    page_icon="🛡️",
    layout="centered",
)

# -----------------------------
# CSS (background + hovers)
# -----------------------------
st.markdown(
    f"""
    <style>
    .stApp {{
        background-image: url("data:image/jpeg;base64,{bg_base64}");
        background-size: contain;
        background-position: center top;
        background-repeat: no-repeat;
        background-attachment: fixed;
        background-color: #000000;
        color: #f9fafb;
        font-family: "Segoe UI", system-ui, sans-serif;
    }}
    .overlay-card {{
        background: rgba(15, 23, 42, 0.86);
        border-radius: 1rem;
        padding: 1.4rem 1.6rem;
        border: 1px solid rgba(148, 163, 184, 0.7);
        box-shadow: 0 20px 45px rgba(0, 0, 0, 0.85);
        max-width: 880px;
        margin: 3.5rem auto 2rem auto;
        transition: transform 0.18s ease, box-shadow 0.18s ease, border-color 0.18s ease;
    }}
    .overlay-card:hover {{
        transform: translateY(-3px);
        box-shadow: 0 26px 60px rgba(0, 0, 0, 0.95);
        border-color: rgba(96, 165, 250, 0.9);
    }}

    .upload-card, .result-card {{
        background: rgba(15, 23, 42, 0.9);
        border-radius: 0.9rem;
        padding: 0.9rem 1.0rem;
        border: 1px solid rgba(148, 163, 184, 0.7);
        box-shadow: 0 10px 25px rgba(0, 0, 0, 0.7);
        transition: transform 0.16s ease, box-shadow 0.16s ease, border-color 0.16s ease;
    }}
    .upload-card:hover, .result-card:hover {{
        transform: translateY(-2px);
        box-shadow: 0 16px 36px rgba(0, 0, 0, 0.9);
        border-color: rgba(96, 165, 250, 0.95);
    }}

    .hero-title {{
        font-size: 2.2rem;
        font-weight: 800;
        text-align: center;
        color: #e5e7eb;
        margin-bottom: 0.1rem;
    }}
    .hero-subtitle {{
        text-align: center;
        color: #9ca3af;
        font-size: 0.95rem;
        margin-bottom: 0.9rem;
    }}
    .label-row {{
        text-align: center;
        margin-bottom: 1.1rem;
        font-size: 0.8rem;
        color: #e5e7eb;
    }}
    .pill {{
        display: inline-flex;
        align-items: center;
        gap: 0.25rem;
        padding: 0.18rem 0.6rem;
        border-radius: 999px;
        border: 1px solid rgba(148, 163, 184, 0.8);
        margin: 0 0.3rem;
        background: rgba(15, 23, 42, 0.7);
    }}
    .metric-label {{
        font-size: 0.85rem;
        color: #9ca3af;
    }}
    .metric-value {{
        font-size: 1.08rem;
        font-weight: 700;
        color: #f9fafb;
    }}
    .reason-text {{
        font-size: 0.9rem;
        color: #e5e7eb;
    }}
    .upload-btn > div > button {{
        background: #2563eb !important;
        border: none !important;
        color: #f9fafb !important;
        font-weight: 600 !important;
        border-radius: 999px !important;
    }}
    .upload-btn > div > button:hover {{
        filter: brightness(1.05);
    }}
    .info-note {{
        margin-top: 0.7rem;
        font-size: 0.83rem;
        color: #d1d5db;
        border-radius: 0.6rem;
        padding: 0.45rem 0.6rem;
        border: 1px solid rgba(148, 163, 184, 0.7);
        background: rgba(15, 23, 42, 0.85);
        transition: transform 0.15s ease, box-shadow 0.15s ease,
                    border-color 0.15s ease, background 0.15s ease;
    }}
    .info-note:hover {{
        transform: translateY(-1px);
        box-shadow: 0 10px 22px rgba(0, 0, 0, 0.9);
        border-color: rgba(96, 165, 250, 0.95);
        background: rgba(17, 24, 39, 0.95);
    }}
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown('<div class="overlay-card">', unsafe_allow_html=True)

st.markdown('<div class="hero-title">Deepfake Guard</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="hero-subtitle">Analyse a face and estimate whether it is more likely REAL or FAKE.</div>',
    unsafe_allow_html=True,
)
st.markdown(
    '<div class="label-row">'
    '<span class="pill">✅ Real (camera‑like)</span>'
    '<span class="pill">🎭 Fake / manipulated</span>'
    '</div>',
    unsafe_allow_html=True,
)

# -----------------------------
# Model & transforms
# -----------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
model.fc = nn.Linear(model.fc.in_features, 2)
model.load_state_dict(torch.load("deepfake_model.pth", map_location=device))
model.to(device)
model.eval()

face_detector = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

transform_final = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

def predict_with_reason(image_pil):
    img = image_pil.convert("RGB")
    with torch.no_grad():
        inp = transform_final(img).unsqueeze(0).to(device)
        out = model(inp)
        prob = torch.softmax(out, dim=1)
        fake_prob = prob[0][0].item()   # class 0 = fake
        real_prob = prob[0][1].item()   # class 1 = real

    if fake_prob > real_prob:
        label = "Fake"
        conf = fake_prob
        reason = (
            "The face’s texture, lighting and overall structure are closer to fake faces "
            "seen during training (deepfakes / AI‑generated images).[web:36][web:40]"
        )
    else:
        label = "Real"
        conf = real_prob
        reason = (
            "Noise, texture and facial appearance are more consistent with real‑camera faces "
            "from the training data, so the model leans towards REAL.[web:46]"
        )

    return label, conf, fake_prob, real_prob, reason

# -----------------------------
# Layout inside card
# -----------------------------
left, right = st.columns([1, 1])

with left:
    st.markdown("### Drop a suspect face 👀")
    st.markdown('<div class="upload-card upload-btn">', unsafe_allow_html=True)
    uploaded = st.file_uploader(
        "Drag & drop or browse (JPG / JPEG / PNG)",
        type=["jpg", "jpeg", "png"],
        label_visibility="collapsed",
    )
    st.markdown("</div>", unsafe_allow_html=True)

    st.markdown(
        """
        **Tips**
        - Use a single, clear face with good lighting.  
        - Avoid heavy filters or group photos.  
        - This is a research demo, not forensic proof.
        """
    )

    st.markdown(
        """
        <div class="info-note">
        <b>Why deepfake detection matters & how to stay safe</b><br>
        • Deepfakes can be used for scams, identity theft and spreading false news, so detecting them helps protect trust and reputation.[web:36][web:42]<br>
        • Be cautious with unexpected video or voice calls, verify suspicious requests on another channel, and enable multi‑factor authentication on important accounts.[web:41][web:44][web:47]
        </div>
        """,
        unsafe_allow_html=True,
    )

with right:
    if uploaded:
        img = Image.open(uploaded).convert("RGB")

        with st.spinner("Comparing this face to learned real and fake patterns..."):
            time.sleep(0.3)
            label, conf, fake_p, real_p, reason = predict_with_reason(img)

        header = "🟢 Prediction: REAL" if label == "Real" else "🔴 Prediction: FAKE / MANIPULATED"

        st.markdown('<div class="result-card">', unsafe_allow_html=True)
        st.image(img, caption="Uploaded image", use_container_width=True)

        st.markdown(
            f"""
            <br>
            <div class="metric-label">Result</div>
            <div class="metric-value">{header}</div>
            <br>
            <div class="metric-label">Overall confidence</div>
            <div class="metric-value">{conf*100:.2f}%</div>
            <br>
            <div class="metric-label">Class probabilities</div>
            <div class="metric-value">
                Fake: {fake_p*100:.2f}% &nbsp;&nbsp;|&nbsp;&nbsp;
                Real: {real_p*100:.2f}%
            </div>
            <br>
            <div class="metric-label">Why this result?</div>
            <div class="reason-text">{reason}</div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown("</div>", unsafe_allow_html=True)
    else:
        st.markdown(
            """
            <div class="result-card">
                <h4>Waiting for an image</h4>
                Upload a face on the left to see how the model scores it.
            </div>
            """,
            unsafe_allow_html=True,
        )

st.markdown('</div>', unsafe_allow_html=True)
