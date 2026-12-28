
from ultralytics import YOLO
from pathlib import Path
import random

# Load the old best model.
model = YOLO(
    r"C:\Users\acer\OneDrive\Desktop\runs\detect\runs\detect\road_damage_continue\weights\best.pt"
)

# Use validation images that were not used for training.
image_folder = Path("dataset/yolo/images/val")

# Find all available images.
images = []

for extension in ["*.jpg", "*.jpeg", "*.png"]:
    images.extend(image_folder.glob(extension))

if len(images) < 20:
    raise ValueError("Fewer than 20 validation images found.")

# Select 20 images randomly using a fixed seed.
random.seed(42)
selected_images = random.sample(images, 20)

# Create a folder for the prediction results.
output_folder = Path("runs/evaluation/old_model")
output_folder.mkdir(parents=True, exist_ok=True)

total_detections = 0

# Test the model on all 20 images.
for image_path in selected_images:

    results = model.predict(
        source=str(image_path),
        imgsz=416,
        conf=0.10,
        device=0,
        verbose=False
    )

    result = results[0]
    count = len(result.boxes)
    total_detections += count

    print("\nImage:", image_path.name)
    print("Detections:", count)

    # Display the predicted class and confidence.
    for box in result.boxes:
        class_id = int(box.cls[0])
        confidence = float(box.conf[0]) * 100

        print(
            model.names[class_id],
            "-",
            round(confidence, 2),
            "%"
        )

    # Save the image with bounding boxes.
    result.save(filename=str(output_folder / image_path.name))

print("\nEvaluation completed.")
print("Images tested:", len(selected_images))
print("Total detections:", total_detections)
print("Saved results:", output_folder)
