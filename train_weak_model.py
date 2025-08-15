from ultralytics import YOLO

# Load model architecture
model = YOLO('yolov8n.yaml')  # weak model

# Train the model
model.train(
    data='data.yaml',
    epochs=30,
    imgsz=640,
    batch=8,
    name='wbc_weak_model'
)
