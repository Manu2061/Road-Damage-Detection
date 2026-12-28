
import torch
from ultralytics import YOLO

# Check that CUDA is available
assert torch.cuda.is_available(), "CUDA GPU not detected!"

# Display the GPU being used
print("Using GPU:", torch.cuda.get_device_name(0))

# Load our lightweight YOLOv8 Nano model
model = YOLO("experiments/assets/yolov8n.pt")

# Check the model's parameter count
parameters = sum(
    p.numel() for p in model.model.parameters()
)

print("YOLO model loaded successfully!")
print("Parameters:", parameters)

# Display the selected training device
print("Training device: 0 (NVIDIA GPU)")
