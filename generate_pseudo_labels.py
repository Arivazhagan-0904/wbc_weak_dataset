from ultralytics import YOLO
from pathlib import Path
import os

# Load trained model
model = YOLO("runs/detect/train10/weights/best.pt")
runs
# Inference on all images in the 'unlabeled_images' folder
image_folder = "unlabeled_images"
output_folder = "runs/detect/pseudo_labels"

# Run prediction
results = model.predict(source=, save=True, save_txt=True, project="runs/detect", name="pseudo_labels",batch=1)

print("Pseudo labeling complete!")
