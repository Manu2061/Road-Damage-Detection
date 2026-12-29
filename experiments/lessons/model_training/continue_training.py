
from ultralytics import YOLO

# Load the best model saved during our previous 5-epoch training.
# This allows us to continue learning from its existing weights.
model = YOLO(
    r"C:\Users\acer\OneDrive\Desktop\runs\detect\runs\detect\road_damage_5epoch\weights\best.pt"
)

# Continue training on the same prepared dataset.
model.train(
    data="data.yaml",
    epochs=10,          # Train for up to 10 additional epochs
    imgsz=416,          # Keep image size manageable for our GPU
    batch=2,            # Small batch to control GPU memory usage
    device=0,           # Use the NVIDIA RTX 2050
    workers=0,
    cache=False,        # Avoid loading the entire dataset into RAM
    amp=True,           # Use mixed precision to reduce GPU memory use
    patience=5,         # Stop if validation performance stops improving
    project="runs/detect",
    name="road_damage_continue",
    plots=True
)

print("Additional training completed.")
