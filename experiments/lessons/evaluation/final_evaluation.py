
from ultralytics import YOLO

# Load our current best model from Lesson 44.
model = YOLO(
    r"C:\Users\acer\OneDrive\Desktop\runs\detect\runs\detect\road_damage_continue\weights\best.pt"
)

# Evaluate predictions against the actual validation labels.
# Ultralytics calculates precision, recall and mAP automatically.
metrics = model.val(
    data="data.yaml",
    imgsz=416,
    batch=2,
    device=0,
    workers=0,
    plots=True
)

# Display the main evaluation metrics.
print("\n========== FINAL MODEL EVALUATION ==========")

print(f"Precision: {metrics.box.mp:.4f}")
print(f"Recall: {metrics.box.mr:.4f}")
print(f"mAP50: {metrics.box.map50:.4f}")
print(f"mAP50-95: {metrics.box.map:.4f}")

print("\nEvaluation completed.")
