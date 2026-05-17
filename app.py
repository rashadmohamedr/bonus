import streamlit as st
import torch
from torchvision import transforms
from PIL import Image
import pandas as pd
import torch.nn as nn
import json

# ----- Page Config -----
st.set_page_config(page_title="CNN Predictor Comparison", layout="wide")

# ----- Theme & Styling (CSS) -----
st.markdown("""
<style>
/* Base background overrides */
[data-testid="stAppViewContainer"] {
    background-color: #1a1a1d;
    color: #e6e6e6;
}

/* Custom Header */
.header-container {
    text-align: center;
    padding: 1rem 0 2rem 0;
    margin-bottom: 2rem;
    border-bottom: 1px solid #c4794b;
}
.header-title {
    color: #c4794b;
    font-size: 2.5rem;
    font-weight: 700;
    margin: 0;
}
.header-subtitle {
    color: #999;
    font-size: 1.1rem;
    margin-top: 0.5rem;
}

/* Prediction Card */
.pred-card {
    background-color: #26262a;
    border-left: 4px solid #c4794b;
    border-radius: 6px;
    padding: 1rem 1.5rem;
    margin-bottom: 1rem;
    box-shadow: 0 2px 4px rgba(0,0,0,0.2);
}
.pred-card-title {
    color: #c4794b;
    font-size: 1.1rem;
    font-weight: 600;
    margin-bottom: 0.5rem;
}
.pred-card-text {
    color: #e6e6e6;
    margin: 0.25rem 0;
}

/* Placeholder */
.placeholder-box {
    display: flex;
    align-items: center;
    justify-content: center;
    min-height: 200px;
    background-color: #26262a;
    border: 2px dashed #444;
    border-radius: 8px;
    color: #777;
    text-align: center;
    padding: 1rem;
}
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="header-container">
    <h1 class="header-title">Traffic Sign CNN Comparator</h1>
    <div class="header-subtitle">Evaluate and compare the Classical and Augmented models on traffic signs</div>
</div>
""", unsafe_allow_html=True)

# ----- Model Definition -----

def conv_bn_relu(in_c, out_c, k=3, s=1, p=1):
    return nn.Sequential(
        nn.Conv2d(in_c, out_c, kernel_size=k, stride=s, padding=p, bias=False),
        nn.BatchNorm2d(out_c),
        nn.ReLU(inplace=True),
    )


class _Block(nn.Module):
    def __init__(self, in_c: int, out_c: int, downsample: bool):
        super().__init__()
        self.conv1 = conv_bn_relu(in_c, out_c)
        self.conv2 = conv_bn_relu(out_c, out_c)
        self.pool = nn.MaxPool2d(2, 2) if downsample else nn.Identity()

    def forward(self, x):
        return self.pool(self.conv2(self.conv1(x)))


class BaselineCNN(nn.Module):
    def __init__(self, num_classes: int, dropout: float = 0.3):
        super().__init__()
        # Stem
        self.stem = nn.Sequential(
            conv_bn_relu(3, 64, k=7, s=2, p=3),        # 96 -> 48
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),  # 48 -> 24
        )
        # Body
        self.block1 = _Block(64, 128, downsample=True)    # 24 -> 12
        self.block2 = _Block(128, 256, downsample=True)   # 12 -> 6
        self.block3 = _Block(256, 256, downsample=False)  # 6  -> 6
        # Head
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(256, num_classes)

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=0.01)
                nn.init.zeros_(m.bias)

    def forward(self, x):
        x = self.stem(x)
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.gap(x).flatten(1)
        x = self.dropout(x)
        return self.fc(x)

# ----------------------------

@st.cache_resource
def load_models():
    # Load Classical Model
    try:
        checkpoint_classical = torch.load("classical_best.pt", map_location=torch.device('cpu'), weights_only=False)
        state_dict_classical = checkpoint_classical['model']
        num_classes_classical = state_dict_classical['fc.weight'].shape[0]
        model_classical = BaselineCNN(num_classes=num_classes_classical)
        model_classical.load_state_dict(state_dict_classical)
        model_classical.eval()
    except Exception as e:
        st.error(f"Error loading classical model: {e}")
        model_classical = None
        
    # Load Augmented Model
    try:
        checkpoint_aug = torch.load("aug_best.pt", map_location=torch.device('cpu'), weights_only=False)
        state_dict_aug = checkpoint_aug['model']
        num_classes_aug = state_dict_aug['fc.weight'].shape[0]
        model_aug = BaselineCNN(num_classes=num_classes_aug)
        model_aug.load_state_dict(state_dict_aug)
        model_aug.eval()
    except Exception as e:
        st.error(f"Error loading augmented model: {e}")
        model_aug = None
        
    return model_classical, model_aug

@st.cache_data
def load_labels():
    try:
        with open("label_map.json", "r") as f:
            data = json.load(f)
        return data.get("int_to_label", {})
    except Exception as e:
        st.error(f"Error loading labes: {e}")
        return {}


model_classical, model_aug = load_models()
labels_map = load_labels()

# ----- Preprocessing & Inference -----
transform = transforms.Compose([
    transforms.Resize((96, 96)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]) 
])

col_upload, col_preview, col_predictions = st.columns([1.5, 1.5, 2])

with col_upload:
    st.markdown("### Upload Image")
    uploaded_file = st.file_uploader("Upload an Image", type=["jpg", "jpeg", "png"], label_visibility="collapsed")

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert('RGB')
    input_tensor = transform(image).unsqueeze(0)
    
    with col_preview:
        st.markdown("### Preview")
        st.image(image, use_container_width=True)
    
    with col_predictions:
        st.markdown("### Predictions")
        if model_classical:
            with torch.no_grad():
                outputs = model_classical(input_tensor)
                probs = torch.nn.functional.softmax(outputs, dim=1)
                max_prob, predicted = torch.max(probs, 1)
                pred_classical_idx = predicted.item()
                prob_classical = max_prob.item() * 100
                label_classical = labels_map.get(str(pred_classical_idx), f"Unknown ({pred_classical_idx})")
                
                st.markdown(f"""
                <div class="pred-card">
                    <div class="pred-card-title">Classical Model</div>
                    <div class="pred-card-text"><strong>Class ID:</strong> {pred_classical_idx}</div>
                    <div class="pred-card-text"><strong>Label:</strong> {label_classical}</div>
                    <div class="pred-card-text"><strong>Confidence:</strong> {prob_classical:.2f}%</div>
                </div>
                """, unsafe_allow_html=True)
        
        if model_aug:
            with torch.no_grad():
                outputs = model_aug(input_tensor)
                probs = torch.nn.functional.softmax(outputs, dim=1)
                max_prob, predicted = torch.max(probs, 1)
                pred_aug_idx = predicted.item()
                prob_aug = max_prob.item() * 100
                label_aug = labels_map.get(str(pred_aug_idx), f"Unknown ({pred_aug_idx})")
                
                st.markdown(f"""
                <div class="pred-card">
                    <div class="pred-card-title">Augmented Model</div>
                    <div class="pred-card-text"><strong>Class ID:</strong> {pred_aug_idx}</div>
                    <div class="pred-card-text"><strong>Label:</strong> {label_aug}</div>
                    <div class="pred-card-text"><strong>Confidence:</strong> {prob_aug:.2f}%</div>
                </div>
                """, unsafe_allow_html=True)

else:
    with col_preview:
        st.markdown("### Preview")
        st.markdown('<div class="placeholder-box">No image uploaded yet.<br>Upload an image from the left panel.</div>', unsafe_allow_html=True)
        
    with col_predictions:
        st.markdown("### Predictions")
        st.markdown('<div class="placeholder-box">Awaiting image upload...</div>', unsafe_allow_html=True)

