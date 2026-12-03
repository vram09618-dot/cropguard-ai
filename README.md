# 🌱 CropGuard AI: Crop Disease & Pest Doctor

An AI-powered web application that diagnoses crop leaf diseases across **38 plant-disease classes**, visualizes infected leaf regions using **Grad-CAM** explainability heatmaps, and generates spoken treatment instructions via **gTTS** text-to-speech.

🔗 **Live Web App:** [https://plantleafcropguard.streamlit.app](https://plantleafcropguard.streamlit.app)

---

## ✨ Key Features

- **38-Class Crop Disease Classification:** Powered by a fine-tuned **MobileNetV2** convolutional neural network trained on the PlantVillage dataset.
- **Visual Explainability (Grad-CAM):** Overlays class activation heatmaps onto uploaded leaf photos using **OpenCV** so users can inspect exact lesion and infection areas.
- **Actionable Agronomic Advisories:** Maps each predicted condition to structured symptoms, organic/chemical remedies, and preventive measures.
- **Voice Treatment Guidance:** Converts treatment instructions into playable audio using **Google Text-to-Speech (gTTS)** for accessible field use.
- **Cloud-Hosted & Mobile-Ready:** Deployed on **Streamlit Community Cloud** for instant browser access on smartphones, tablets, and desktops.

---

## 🛠️ Tech Stack

| Layer | Technologies |
| :--- | :--- |
| **Language** | Python |
| **Deep Learning** | PyTorch, Torchvision (MobileNetV2) |
| **Computer Vision** | OpenCV, Pillow (PIL), NumPy |
| **Audio / Accessibility** | gTTS (Google Text-to-Speech) |
| **Web Framework & Hosting** | Streamlit, Streamlit Community Cloud |

---

## 📂 Repository Structure

```text
cropguard-ai/
├── app.py                     # Main Streamlit web application & inference pipeline
├── crop_disease_model.pth     # Trained MobileNetV2 PyTorch model weights
├── class_names.json           # Index-to-label mapping for all 38 crop-disease classes
├── disease_info.json          # Structured symptoms, treatments, and prevention guide
└── requirements.txt           # Python dependencies for cloud and local deployment
