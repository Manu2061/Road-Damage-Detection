
from ultralytics import YOLO

# Load the best weights from Lesson 31.
# Update this path if your training output shows a different location.
model = YOLO(
    r"C:\Users\acer\OneDrive\Desktop\runs\detect\runs\detect\road_damage_5epoch\weights\best.pt"
)

# Evaluate the model using validation images.
metrics = model.val(
    data="data.yaml",
    imgsz=416,
    batch=2,
    device=0,
    workers=0,
    plots=True
)

# Display the overall evaluation metrics.
print("\n--- MODEL EVALUATION ---")
print("Precision:", metrics.box.mp)
print("Recall:", metrics.box.mr)
print("mAP50:", metrics.box.map50)
print("mAP50-95:", metrics.box.map)
