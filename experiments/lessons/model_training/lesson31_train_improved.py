
from ultralytics import YOLO

# Start with pretrained YOLOv8n weights.
# This gives us a fresh training run, not a continuation
# of our previous 3-epoch experiment.
model = YOLO("experiments/assets/yolov8n.pt")

# Train using our prepared road-damage dataset.
model.train(
    data="data.yaml",
    epochs=5,          # Short initial experiment
    imgsz=416,         # Keep image size manageable
    batch=2,           # Small batch for 4 GB VRAM
    device=0,          # Use NVIDIA GPU
    workers=0,
    pretrained=True,
    cache=False,       # Avoid loading the full dataset into RAM
    amp=True,          # Mixed precision to reduce GPU memory use
    patience=3,        # Stop early if validation does not improve
    project="runs/detect",
    name="road_damage_5epoch",
    plots=False
)

print("Training experiment completed.")
