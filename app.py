import os
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import streamlit as st
import plotly.graph_objects as go

# 1. Page Configuration
st.set_page_config(page_title="AI Nematode Classifier", page_icon="🌾", layout="centered")

st.title("🌾 Agritech Plant-Parasitic Nematode Classifier")
st.write("Upload a microscopy image to identify the genus of the plant parasite.")

# 2. Define Constants & Device
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
NUM_CLASSES = 7
# Ensure these match the alphabetical order of your dataset folders exactly
CLASS_NAMES = [
    "Helicotylenchus", "Hoplolaimus", "Meloidogyne", 
    "Mesocriconema", "Pratylenchus", "Trichodorus", "Tylenchorhynchus"
]

# 3. Load the Trained Model Architecture
@st.cache_resource # Caches the model so it only loads once into memory
def load_nematode_model():
    # Rebuild the identical ResNet-50 head structure from train.py
    model = models.resnet50()
    num_features = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Linear(num_features, 256),
        nn.ReLU(),
        nn.Dropout(0.3),
        nn.Linear(256, NUM_CLASSES)
    )
    
    # Load your saved weights
    model_path = "models/best_nematode_model.pth"
    if os.path.exists(model_path):
        model.load_state_dict(torch.load(model_path, map_location=DEVICE))
        model = model.to(DEVICE)
        model.eval()
        return model
    else:
        st.error(f"❌ Model file not found at {model_path}. Did you run train.py first?")
        return None

model = load_nematode_model()

# 4. Image Pipeline Transformations (Matches val_transforms from train.py)
inference_transforms = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# 5. UI Elements: File Uploader
uploaded_file = st.file_uploader("Choose a micrograph image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # Display the uploaded image
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Microscope Scan", use_container_width=True)
    
    if model is not None:
        with st.spinner("Analyzing microscopic structural patterns..."):
            # Preprocess the uploaded image
            tensor = inference_transforms(image).unsqueeze(0).to(DEVICE)
            
            # Execute Model Prediction Inference
            with torch.no_grad():
                outputs = model(tensor)
                # Convert logit output scores to percentages/probabilities via Softmax
                probabilities = torch.nn.functional.softmax(outputs[0], dim=0)
            
            # Get the top prediction
            top_prob, top_idx = torch.max(probabilities, 0)
            predicted_genus = CLASS_NAMES[top_idx.item()]
            confidence = top_prob.item() * 100
            
            # Display primary results banner
            st.success(f"📌 **Prediction:** Genus *{predicted_genus}* ({confidence:.2f}% Confidence)")
            
            # Create a clean, interactive horizontal distribution bar chart
            prob_list = [p.item() * 100 for p in probabilities]
            
            fig = go.Figure(go.Bar(
                x=prob_list,
                y=CLASS_NAMES,
                orientation='h',
                marker=dict(color=['#2ecc71' if c == predicted_genus else '#34495e' for c in CLASS_NAMES])
            ))
            
            fig.update_layout(
                title="Classification Probability Distribution",
                xaxis_title="Confidence Percentage (%)",
                yaxis=dict(autorange="reversed"), # Keeps layout structured top-to-bottom
                margin=dict(l=10, r=10, t=40, b=10),
                height=300
            )
            st.plotly_chart(fig, use_container_width=True)