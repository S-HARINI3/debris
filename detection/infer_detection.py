# detection/infer_detection.py
import torch
import torchvision
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.transforms import functional as F
from PIL import Image, ImageDraw
import os
import sys

MODEL_PATH = "detection_model.pth"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
NUM_CLASSES = 3

def load_model():
    model = torchvision.models.detection.fasterrcnn_resnet50_fpn(pretrained=False)
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, NUM_CLASSES)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    model.to(DEVICE)
    model.eval()
    return model

def infer(image_path, output_path=None, conf_thresh=0.5):
    model = load_model()
    img = Image.open(image_path).convert("RGB")
    img_t = F.to_tensor(img).to(DEVICE)
    with torch.no_grad():
        outputs = model([img_t])[0]
    boxes = outputs["boxes"].cpu().numpy()
    scores = outputs["scores"].cpu().numpy()
    labels = outputs["labels"].cpu().numpy()
    draw = ImageDraw.Draw(img)
    for box,score,label in zip(boxes, scores, labels):
        if score < conf_thresh: continue
        x0,y0,x1,y1 = box
        color = (0,255,0) if label==1 else (255,165,0)
        draw.rectangle([x0,y0,x1,y1], outline=color, width=2)
        draw.text((x0, y0-12), f"{'sat' if label==1 else 'deb'} {score:.2f}", fill=color)
    if output_path:
        img.save(output_path)
        print("Saved result to", output_path)
    else:
        img.show()
    # Return detected bboxes
    detections = []
    for box,score,label in zip(boxes, scores, labels):
        if score < conf_thresh: continue
        detections.append({"bbox": box.tolist(), "label": int(label), "score": float(score)})
    return detections

if __name__ == "__main__":
    imgp = sys.argv[1] if len(sys.argv)>1 else "data/synthetic/img_0000.png"
    outp = "data/synthetic/result.png"
    det = infer(imgp, outp)
    print(det)
