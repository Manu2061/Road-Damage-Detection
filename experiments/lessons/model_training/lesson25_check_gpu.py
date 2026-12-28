
import torch
from ultralytics import YOLO

# Check whether PyTorch can detect an NVIDIA GPU
print("CUDA available:", torch.cuda.is_available())

# If GPU is available, display its name and memory
if torch.cuda.is_available():
    print("GPU name:", torch.cuda.get_device_name(0))

    # Display total GPU memory in GB
    total_memory = torch.cuda.get_device_properties(0).total_memory
    print("GPU memory:", round(total_memory / (1024 ** 3), 2), "GB")

# Load the lightweight YOLOv8 Nano pretrained model
# The pretrained weights will download automatically if not present
model = YOLO("experiments/assets/yolov8n.pt")

# Display the number of model parameters
parameters = sum(p.numel() for p in model.model.parameters())

print("Model loaded successfully!")
print("Total parameters:", parameters)
