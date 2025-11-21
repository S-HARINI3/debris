# detection/train_detection.py
import os
import torch
import torchvision
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.transforms import functional as F
from PIL import Image
import json
from torch.utils.data import Dataset, DataLoader
import numpy as np

DATA_DIR = "data/synthetic"
NUM_CLASSES = 3  # background, satellite, debris
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
OUT_MODEL = "detection_model.pth"

class SyntheticDataset(Dataset):
    def __init__(self, root):
        self.root = root
        self.images = sorted([f for f in os.listdir(root) if f.endswith(".png")])
    def __len__(self):
        return len(self.images)
    def __getitem__(self, idx):
        img_name = self.images[idx]
        img_path = os.path.join(self.root, img_name)
        ann_path = img_path.replace(".png", ".json")
        img = Image.open(img_path).convert("RGB")
        w,h = img.size
        with open(ann_path) as f:
            ann = json.load(f)
        boxes = []
        labels = []
        for obj in ann["objects"]:
            x0,y0,x1,y1 = obj["bbox"]
            x0,x1 = max(0,x0), min(w,x1)
            y0,y1 = max(0,y0), min(h,y1)
            boxes.append([x0,y0,x1,y1])
            labels.append(1 if obj["label"]=="satellite" else 2)
        boxes = torch.as_tensor(boxes, dtype=torch.float32)
        labels = torch.as_tensor(labels, dtype=torch.int64)
        image_id = torch.tensor([idx])
        target = {"boxes": boxes, "labels": labels, "image_id": image_id}
        img_tensor = F.to_tensor(img)
        return img_tensor, target

def get_model(num_classes):
    model = torchvision.models.detection.fasterrcnn_resnet50_fpn(pretrained=True)
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
    return model

def collate_fn(batch):
    return tuple(zip(*batch))

def train():
    dataset = SyntheticDataset(DATA_DIR)
    loader = DataLoader(dataset, batch_size=4, shuffle=True, collate_fn=collate_fn, num_workers=2)
    model = get_model(NUM_CLASSES).to(DEVICE)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.SGD(params, lr=0.005, momentum=0.9, weight_decay=0.0005)
    num_epochs = 5
    model.train()
    for epoch in range(num_epochs):
        epoch_loss = 0.0
        for images, targets in loader:
            images = list(img.to(DEVICE) for img in images)
            targets = [{k: v.to(DEVICE) for k,v in t.items()} for t in targets]
            loss_dict = model(images, targets)
            losses = sum(loss for loss in loss_dict.values())
            optimizer.zero_grad()
            losses.backward()
            optimizer.step()
            epoch_loss += losses.item()
        print(f"Epoch {epoch+1}/{num_epochs}, Loss: {epoch_loss:.3f}")
    torch.save(model.state_dict(), OUT_MODEL)
    print("Saved model to", OUT_MODEL)

if __name__ == "__main__":
    train()
