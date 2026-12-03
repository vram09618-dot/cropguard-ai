import io
import json
import cv2
import numpy as np
import streamlit as st
import torch
import torch.nn as nn
from gtts import gTTS
from PIL import Image
from torchvision import models, transforms

st.set_page_config(page_title="CropGuard AI", page_icon="🌱", layout="wide")

with open("class_names.json", "r", encoding="utf-8-sig") as f:
    CLASS_NAMES = json.load(f)

with open("disease_info.json", "r", encoding="utf-8-sig") as f:
    DISEASE_INFO = json.load(f)

@st.cache_resource
def load_model():
    model = models.mobilenet_v2(weights=None)
    model.classifier[1] = nn.Linear(model.last_channel, len(CLASS_NAMES))
    model.load_state_dict(torch.load("crop_disease_model.pth", map_location="cpu"))
    model.eval()
    return model

model = load_model()

def generate_gradcam(model, img_tensor, original_pil, target_class):
    gradients = []
    activations = []

    def backward_hook(module, grad_input, grad_output):
        gradients.append(grad_output[0])

    def forward_hook(module, input, output):
        activations.append(output)

    target_layer = model.features[-1]
    fh = target_layer.register_forward_hook(forward_hook)
    bh = target_layer.register_full_backward_hook(backward_hook)

    output = model(img_tensor)
    model.zero_grad()
    output[0, target_class].backward()

    fh.remove()
    bh.remove()

    pooled_gradients = torch.mean(gradients[0], dim=[0, 2, 3])
    act = activations[0].squeeze(0)
    for i in range(act.shape[0]):
        act[i, :, :] *= pooled_gradients[i]

    heatmap = torch.mean(act, dim=0).detach().numpy()
    heatmap = np.maximum(heatmap, 0)
    if np.max(heatmap) != 0:
        heatmap /= np.max(heatmap)

    orig_np = np.array(original_pil.resize((224, 224)))
    heatmap_resized = cv2.resize(heatmap, (224, 224))
    heatmap_colored = cv2.applyColorMap(np.uint8(255 * heatmap_resized), cv2.COLORMAP_JET)
    heatmap_colored = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB)
    overlay = cv2.addWeighted(orig_np, 0.6, heatmap_colored, 0.4, 0)
    return overlay

def text_to_audio(text, lang="en"):
    tts = gTTS(text=text, lang=lang)
    fp = io.BytesIO()
    tts.write_to_fp(fp)
    fp.seek(0)
    return fp

st.title("🌱 CropGuard AI: Crop Disease & Pest Doctor")
st.write("Upload a clear photo of a crop leaf to diagnose diseases, inspect infected regions, and listen to treatment instructions.")

uploaded_file = st.file_uploader("Upload Leaf Image (JPG/PNG)", type=["jpg", "jpeg", "png"])

if uploaded_file:
    image = Image.open(uploaded_file).convert("RGB")
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    img_tensor = transform(image).unsqueeze(0)

    with torch.no_grad():
        outputs = model(img_tensor)
        probs = torch.nn.functional.softmax(outputs[0], dim=0)
        conf, pred_idx = torch.max(probs, 0)

    predicted_label = CLASS_NAMES[pred_idx.item()]
    confidence = conf.item() * 100
    heatmap_img = generate_gradcam(model, img_tensor, image, pred_idx.item())

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Uploaded Leaf")
        st.image(image, use_container_width=True)
    with col2:
        st.subheader("AI Infection Focus (Grad-CAM)")
        st.image(heatmap_img, caption="Red/Yellow zones show where the AI detected disease spots", use_container_width=True)

    st.divider()
    info = DISEASE_INFO.get(predicted_label, {
        "crop": "Detected Crop",
        "disease": predicted_label.replace("___", " - "),
        "severity": "Check agricultural officer",
        "organic_cure": "Prune affected leaves and apply neem oil spray.",
        "chemical_cure": "Consult local agro-center for targeted fungicide.",
        "prevention": "Ensure proper drainage and crop rotation."
    })

    st.success(f"**Diagnosis:** {info['disease']}  |  **Confidence:** {confidence:.1f}%")
    st.warning(f"**Severity Level:** {info['severity']}")

    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("### 🌿 Organic Treatment")
        st.write(info["organic_cure"])
    with c2:
        st.markdown("### 🧪 Chemical Treatment")
        st.write(info["chemical_cure"])
    with c3:
        st.markdown("### 🛡️ Prevention")
        st.write(info["prevention"])

    st.divider()
    st.subheader("🔊 Listen to Treatment Instructions")

    lang_choice = st.radio(
        "Select Audio Language:",
        ["English", "ಕನ್ನಡ (Kannada)", "हिन्दी (Hindi)"],
        horizontal=True
    )

    if lang_choice == "ಕನ್ನಡ (Kannada)":
        lang_code = "kn"
        voice_summary = info.get("voice_kn", f"Diagnosis: {info['disease']}")
    elif lang_choice == "हिन्दी (Hindi)":
        lang_code = "hi"
        voice_summary = info.get("voice_hi", f"Diagnosis: {info['disease']}")
    else:
        lang_code = "en"
        voice_summary = (
            f"Diagnosis: {info['disease']}. "
            f"Organic treatment: {info['organic_cure']} "
            f"Chemical treatment: {info['chemical_cure']}"
        )

    if st.button("Generate Audio Guide"):
        audio_bytes = text_to_audio(voice_summary, lang=lang_code)
        st.audio(audio_bytes, format="audio/mp3")
