import torch
from ultralytics import YOLO

# Load model
model = YOLO('yolov12n.pt')
det_model = model.model

# We can print the module list
print(det_model.model)
