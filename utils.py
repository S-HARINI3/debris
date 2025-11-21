# utils.py
import numpy as np

def bbox_center(bbox):
    x0,y0,x1,y1 = bbox
    return ((x0+x1)/2.0, (y0+y1)/2.0)

def pixel_to_line_of_sight(pixel_x, pixel_y, image_w, image_h, fov_deg=60):
    # Returns a unit direction vector in camera frame as a simple pinhole camera approx
    # NOTE: This is a simplified placeholder. Real conversion requires camera intrinsics & attitude.
    fov = np.deg2rad(fov_deg)
    cx, cy = image_w/2.0, image_h/2.0
    nx = (pixel_x - cx) / cx
    ny = (pixel_y - cy) / cy
    # direction in camera frame
    z = 1.0 / np.tan(fov/2)
    vec = np.array([nx, ny, z])
    vec = vec / np.linalg.norm(vec)
    return vec
