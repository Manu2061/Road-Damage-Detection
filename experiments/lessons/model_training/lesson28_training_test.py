
import torch
from ultralytics import YOLO

# Make sure the NVIDIA GPU is available
if not torch.cuda.is_available():
    raise RuntimeError("CUDA GPU is not available!")

print("GPU:", torch.cuda.get_device_name(0))

# Load pretrained YOLOv8 Nano weights
# These weights provide general visual features
model = YOLO("experiments/assets/yolov8n.pt")

print("Starting road damage training test...")

# Fine-tune YOLO using our four-class road damage dataset
model.train(
    data="data.yaml",          # Dataset configuration
    epochs=3,                  # Short test: only 3 epochs
    imgsz=416,                 # Resize images to 416 x 416
    batch=2,                   # Two images per training batch
    device=0,                   # Use NVIDIA GPU
    workers=0,                  # Safer multiprocessing setting on Windows
    pretrained=True,            # Use pretrained weights
    cache=False,                # Avoid loading entire dataset into RAM
    amp=True,                   # Use mixed precision where supported
    project="runs/detect",      # Training output directory
    name="road_damage_test",   # Experiment name
    plots=False                 # Avoid unnecessary plots during test
)

print("Training test completed!")
