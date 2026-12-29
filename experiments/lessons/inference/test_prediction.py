
from ultralytics import YOLO
import os

# Path to our best trained model
MODEL_PATH = (
    r"C:\Users\acer\OneDrive\Desktop\runs\detect"
    r"\runs\detect\road_damage_test\weights\best.pt"
)

# Test image from our validation dataset
IMAGE_PATH = (
    "dataset/yolo/images/val/India_000005.jpg"
)

# Check whether both files exist
assert os.path.exists(MODEL_PATH), "Model weights not found!"
assert os.path.exists(IMAGE_PATH), "Test image not found!"

# Load our trained road damage model
model = YOLO(MODEL_PATH)

# Predict road damage in the test image
results = model.predict(
    source=IMAGE_PATH,
    imgsz=416,
    conf=0.01,
    device=0,
    save=True
)

# Display detected objects
for result in results:
    print("\nDetection results:")

    if len(result.boxes) == 0:
        print("No damage detected.")
    else:
        for box in result.boxes:
            class_id = int(box.cls[0])
            confidence = float(box.conf[0])

            print("Class:", model.names[class_id])
            print("Confidence:", round(confidence, 3))

print("\nPrediction completed!")
