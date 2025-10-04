import streamlit as st
import pandas as pd
from transformers import pipeline, AutoTokenizer, AutoModelForSequenceClassification
from PIL import Image
import torch
import torchvision.transforms as transforms
import torchvision.models as models
import numpy as np
import matplotlib.pyplot as plt
import re

# ---------------------------
# Title
# ---------------------------
st.title("🩺 Medical Report AI Assistant (Text + X-ray)")
st.markdown("### Radiology/Pathology Analysis + Risk Prediction")
st.warning("⚠️ Demo AI only. Not for medical diagnosis.")

# ---------------------------
# Load Models
# ---------------------------
@st.cache_resource
def load_models():
    summarizer = pipeline("summarization", model="google/flan-t5-base", framework="pt")
    ner_pipeline = pipeline("ner", model="dslim/bert-base-NER", aggregation_strategy="simple")

    # CheXNet (DenseNet121 pre-trained on ChestX-ray14)
    chexnet = models.densenet121(pretrained=True)
    num_ftrs = chexnet.classifier.in_features
    chexnet.classifier = torch.nn.Linear(num_ftrs, 14)  # 14 conditions
    # You would load pretrained weights here if you have them:
    # chexnet.load_state_dict(torch.load("chexnet.pth", map_location="cpu"))
    chexnet.eval()

    return summarizer, ner_pipeline, chexnet

summarizer, ner_pipeline, chexnet = load_models()

# disease labels from NIH ChestX-ray14
disease_labels = [
    "Atelectasis","Cardiomegaly","Effusion","Infiltration","Mass","Nodule",
    "Pneumonia","Pneumothorax","Consolidation","Edema","Emphysema",
    "Fibrosis","Pleural_Thickening","Hernia"
]

# ---------------------------
# Text Anonymization
# ---------------------------
def anonymize_text(text):
    patterns = [
        r"\b[A-Z][a-z]+\s[A-Z][a-z]+\b",
        r"\d{2}/\d{2}/\d{4}",
        r"\b\d{10}\b",
        r"MRN[: ]?\d+",
        r"Hospital|Clinic|Medical Center",
    ]
    for p in patterns:
        text = re.sub(p, "[REDACTED]", text)
    return text

# ---------------------------
# Report Analysis
# ---------------------------
def analyze_report(text):
    clean_text = anonymize_text(text)
    max_chunk = 800
    chunks = [clean_text[i:i+max_chunk] for i in range(0, len(clean_text), max_chunk)]
    summaries = [summarizer(chunk, max_length=120, min_length=30, do_sample=False)[0]['summary_text']
                 for chunk in chunks]
    final_summary = " ".join(summaries)

    entities = ner_pipeline(final_summary)
    extracted = [(ent['word'], ent['entity_group'], round(ent['score'], 2)) for ent in entities]

    # crude risk: if critical keywords appear
    risk_keywords = ["cancer","pneumonia","fracture","severe"]
    text_risk = max([0.9 if k in final_summary.lower() else 0.3 for k in risk_keywords], default=0.1)

    return final_summary, extracted, text_risk

# ---------------------------
# Image Analysis (CheXNet forward pass)
# ---------------------------
def analyze_image(img):
    transform = transforms.Compose([
        transforms.Resize((224,224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
    ])
    img_t = transform(img).unsqueeze(0)

    with torch.no_grad():
        outputs = chexnet(img_t)
        probs = torch.sigmoid(outputs)[0].numpy()

    predictions = {disease_labels[i]: float(probs[i]) for i in range(len(disease_labels))}
    top_pred = max(predictions, key=predictions.get)

    # risk score = pneumonia probability (demo focus)
    pneumonia_risk = predictions.get("Pneumonia", 0.0)

    return predictions, pneumonia_risk

# ---------------------------
# Risk Fusion
# ---------------------------
def calculate_risk(text_risk, image_risk):
    final_score = (0.5 * text_risk) + (0.5 * image_risk)
    if final_score >= 0.75:
        return "High", round(final_score*100,2)
    elif final_score >= 0.4:
        return "Medium", round(final_score*100,2)
    else:
        return "Low", round(final_score*100,2)

# ---------------------------
# File Upload (Text Report)
# ---------------------------
uploaded_file = st.file_uploader("📄 Upload medical report (.txt)", type=["txt"])

report_summary, entities, text_risk = None, None, 0.0
if uploaded_file is not None:
    text = uploaded_file.read().decode("utf-8")
    report_summary, entities, text_risk = analyze_report(text)
    st.subheader("📝 Report Summary")
    st.write(report_summary)
    st.subheader("🔍 Detected Entities")
    st.write(entities)

# ---------------------------
# Image Upload (X-ray)
# ---------------------------
st.subheader("🩻 Upload X-ray")
image_file = st.file_uploader("Upload image", type=["jpg", "jpeg", "png"])

if image_file is not None:
    img = Image.open(image_file).convert("RGB")
    st.image(img, caption="Uploaded Image", use_column_width=True)

    predictions, image_risk = analyze_image(img)
    st.subheader("📊 Image Predictions")
    for d, p in predictions.items():
        st.write(f"- {d} → {p*100:.2f}%")

    # ---------------------------
    # Fusion: Text + Image
    # ---------------------------
    if report_summary:
        st.subheader("🚨 Final Risk Assessment")
        level, conf = calculate_risk(text_risk, image_risk)
        st.success(f"{level} Risk ({conf}% confidence)")
