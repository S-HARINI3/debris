import streamlit as st
import torch
import torchvision
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.transforms import functional as F
from PIL import Image, ImageDraw
import io

# -----------------------------
# PAGE CONFIGURATION
# -----------------------------
st.set_page_config(
    page_title="Space Debris Detection",
    page_icon="🛰️",
    layout="wide",
)

st.markdown(
    """
    <style>
        .centered-title {
            text-align: center;
            font-size: 36px;
            font-weight: bold;
            padding-bottom: 10px;
        }
        .sub-header {
            text-align: center;
            font-size: 20px;
            color: #666;
            padding-bottom: 30px;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

# -----------------------------
# LOAD MODEL
# -----------------------------
MODEL_PATH = "detection_model.pth"
NUM_CLASSES = 3  # background, satellite, debris

@st.cache_resource
def load_model():
    model = torchvision.models.detection.fasterrcnn_resnet50_fpn(pretrained=False)
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, NUM_CLASSES)
    model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu"))
    model.eval()
    return model

model = load_model()

# -----------------------------
# SIDEBAR
# -----------------------------
st.sidebar.title("🛰️ Project Info")
st.sidebar.write(
    """
    **AI-Based Space Debris Detection**

    Upload a space image and the system will automatically detect:
    - 🟩 Satellite  
    - 🟧 Debris

    This UI is built using **Streamlit**.
    """
)

st.sidebar.markdown("---")
st.sidebar.write("Developed for concept demonstration.")

# -----------------------------
# MAIN PAGE TITLE
# -----------------------------
st.markdown("<div class='centered-title'>🚀 Space Debris Detection System</div>", unsafe_allow_html=True)
st.markdown("<div class='sub-header'>Upload an image to analyze space debris and satellite objects.</div>", unsafe_allow_html=True)

# -----------------------------
# FILE UPLOADER
# -----------------------------
uploaded_file = st.file_uploader("📷 Upload Space Image", type=["jpg", "png"])

if uploaded_file:
    col1, col2 = st.columns(2)

    # Show Original Image
    with col1:
        st.subheader("🖼️ Original Image")
        original_img = Image.open(uploaded_file).convert("RGB")
        st.image(original_img, use_column_width=True)

    # Process Image
    img_t = F.to_tensor(original_img)

    with torch.no_grad():
        output = model([img_t])[0]

    # Draw Results
    result_img = original_img.copy()
    draw = ImageDraw.Draw(result_img)

    for box, score, label in zip(output["boxes"], output["scores"], output["labels"]):
        if score > 0.5:
            color = "green" if label == 1 else "orange"
            draw.rectangle(box.tolist(), outline=color, width=3)
            label_name = "Satellite" if label == 1 else "Debris"
            draw.text((box[0], box[1]), f"{label_name} {score:.2f}", fill=color)

    # Display Result
    with col2:
        st.subheader("🔍 Detection Result")
        st.image(result_img, use_column_width=True)

    # Download Button
    buf = io.BytesIO()
    result_img.save(buf, format="PNG")
    byte_im = buf.getvalue()

    st.download_button(
        label="📥 Download Processed Image",
        data=byte_im,
        file_name="detected_result.png",
        mime="image/png",
    )
