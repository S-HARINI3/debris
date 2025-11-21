import os
import torch
import torchvision
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.transforms import functional as F
from PIL import Image, ImageDraw

MODEL_PATH = "detection_model.pth"
INPUT_DIR = "data/synthetic"       # folder containing images
OUTPUT_DIR = "data/results"        # folder to save results
NUM_CLASSES = 3

os.makedirs(OUTPUT_DIR, exist_ok=True)

def load_model():
    model = torchvision.models.detection.fasterrcnn_resnet50_fpn(pretrained=False)
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, NUM_CLASSES)
    model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu"))
    model.eval()
    return model

model = load_model()

def process_image(img_path):
    img = Image.open(img_path).convert("RGB")
    img_t = F.to_tensor(img)

    # Run inference
    with torch.no_grad():
        outputs = model([img_t])[0]

    # Draw bounding boxes
    draw = ImageDraw.Draw(img)
    for box, score, label in zip(outputs["boxes"], outputs["scores"], outputs["labels"]):
        if score < 0.5:
            continue
        color = "green" if label == 1 else "orange"
        draw.rectangle(box.tolist(), outline=color, width=2)
        draw.text((box[0], box[1]-10), f"{label}:{score:.2f}", fill=color)

    return img

# Process all images
for filename in os.listdir(INPUT_DIR):
    if filename.endswith(".png") or filename.endswith(".jpg"):
        input_path = os.path.join(INPUT_DIR, filename)
        output_path = os.path.join(OUTPUT_DIR, filename)

        result_img = process_image(input_path)
        result_img.save(output_path)

        print(f"Processed: {filename}")

print("Batch inference completed!")
