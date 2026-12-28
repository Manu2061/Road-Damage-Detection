
from ultralytics import YOLO
import torch

# Check that CUDA is available before starting training.
if not torch.cuda.is_available():
    raise RuntimeError("CUDA is not available. Training stopped.")

# Load our previous best model so training continues from learned weights.
model = YOLO(
    r"C:\Users\acer\OneDrive\Desktop\runs\detect\runs\detect\road_damage_continue\weights\best.pt"
)

# Continue training for 20 more epochs.
results = model.train(
    data="data.yaml",
    epochs=20,
    imgsz=416,
    batch=2,
    device=0,
    workers=0,
    cache=False,
    amp=True,
    patience=7,
    project="runs/road_damage",
    name="lesson51_20epochs",
    exist_ok=False,
    plots=True
)

print("Training completed.")
print("Best model:", results.save_dir / "weights" / "best.pt")
