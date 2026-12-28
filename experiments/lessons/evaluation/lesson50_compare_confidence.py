
from ultralytics import YOLO

# Load the best model. This script evaluates it; it does not train.
model = YOLO(
    r"C:\Users\acer\OneDrive\Desktop\runs\detect\runs\detect\road_damage_continue\weights\best.pt"
)

# Test three confidence thresholds using the same validation dataset.
thresholds = [0.10, 0.25, 0.40]

print("\n========== CONFIDENCE THRESHOLD COMPARISON ==========")

for threshold in thresholds:

    print(f"\nTesting confidence threshold: {threshold}")

    # Evaluate the model using this particular confidence threshold.
    metrics = model.val(
        data="data.yaml",
        imgsz=416,
        batch=2,
        device=0,
        workers=0,
        conf=threshold,
        plots=False,
        verbose=False
    )

    # Precision and recall show the effect of accepting
    # predictions at this confidence threshold.
    print(f"Precision: {metrics.box.mp:.4f}")
    print(f"Recall:    {metrics.box.mr:.4f}")
    print(f"mAP50:     {metrics.box.map50:.4f}")
    print(f"mAP50-95:  {metrics.box.map:.4f}")

print("\nThreshold comparison completed.")
