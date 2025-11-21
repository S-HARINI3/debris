# data/generate_synthetic.py
import os
import json
import random
from PIL import Image, ImageDraw, ImageFont
import numpy as np

OUT_DIR = "data/synthetic"
IM_W, IM_H = 640, 640

def draw_satellite(draw, cx, cy, size=30, color=(200,200,255)):
    x0,y0 = cx-size, cy-size
    x1,y1 = cx+size, cy+size
    draw.ellipse([x0,y0,x1,y1], outline=color, width=2)
    # small solar panels
    draw.rectangle([cx+size, cy-8, cx+size+18, cy+8], outline=color)

def draw_debris(draw, cx, cy, size=6, color=(255,200,150)):
    x0,y0 = cx-size, cy-size
    x1,y1 = cx+size, cy+size
    draw.ellipse([x0,y0,x1,y1], fill=color)

def make_image(index, out_dir=OUT_DIR):
    os.makedirs(out_dir, exist_ok=True)
    img = Image.new("RGB", (IM_W, IM_H), (0,0,10))
    draw = ImageDraw.Draw(img)
    # random stars
    for _ in range(200):
        x = random.randint(0, IM_W-1)
        y = random.randint(0, IM_H-1)
        draw.point((x,y), fill=(random.randint(100,255),)*3)
    # draw one satellite
    sat_x = random.randint(150, IM_W-150)
    sat_y = random.randint(150, IM_H-150)
    draw_satellite(draw, sat_x, sat_y, size=random.randint(18,36))
    # draw N debris
    n_debris = random.randint(3,12)
    ann = {"objects": []}
    # Save satellite as object type 0 (satellite), debris as 1
    # Create bounding boxes
    sat_bbox = [sat_x-30, sat_y-30, sat_x+30, sat_y+30]
    ann["objects"].append({"label":"satellite", "bbox":sat_bbox})
    for i in range(n_debris):
        dx = random.randint(0, IM_W-1)
        dy = random.randint(0, IM_H-1)
        size = random.randint(3,10)
        draw_debris(draw, dx, dy, size=size)
        ann["objects"].append({"label":"debris", "bbox":[dx-size, dy-size, dx+size, dy+size]})
    img_path = os.path.join(out_dir, f"img_{index:04d}.png")
    ann_path = os.path.join(out_dir, f"img_{index:04d}.json")
    img.save(img_path)
    with open(ann_path, "w") as f:
        json.dump(ann, f)
    return img_path, ann_path

if __name__ == "__main__":
    for i in range(300):
        make_image(i)
    print("Synthetic dataset generated in", OUT_DIR)
