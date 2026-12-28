
import cv2
import random
from pathlib import Path
from ultralytics import YOLO

# Project folders
IMAGE_DIR = Path("dataset/yolo/images/val")
LABEL_DIR = Path("dataset/yolo/labels/val")
OUTPUT_DIR = Path("runs/evaluation/ground_truth_vs_predictions")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Load the old trained model
model = YOLO(
    r"C:\Users\acer\OneDrive\Desktop\runs\detect\runs\detect\road_damage_continue\weights\best.pt"
)

# Class names must match the IDs in our dataset
CLASS_NAMES = [
    "Longitudinal Crack",
    "Transverse Crack",
    "Alligator Crack",
    "Pothole"
]

# Use the same 20 image names from our previous test
image_names = [
    "India_009716.jpg", "India_001760.jpg",
    "India_000456.jpg", "India_004046.jpg",
    "India_003609.jpg", "India_003346.jpg",
    "India_002194.jpg", "India_001550.jpg",
    "India_008224.jpg", "India_001311.jpg",
    "India_008955.jpg", "India_006391.jpg",
    "India_000556.jpg", "India_000527.jpg",
    "India_001398.jpg", "India_003285.jpg",
    "India_003446.jpg", "India_007630.jpg",
    "India_009104.jpg", "India_000474.jpg"
]

def draw_ground_truth(image, label_path):
    """Draw the manually annotated boxes in green."""

    height, width = image.shape[:2]

    if not label_path.exists():
        print(f"Missing label: {label_path.name}")
        return image

    with open(label_path, "r") as file:
        lines = file.readlines()

    for line in lines:
        values = line.strip().split()

        if len(values) != 5:
            continue

        class_id = int(values[0])
        xc, yc, box_w, box_h = map(float, values[1:])

        # Convert normalized YOLO coordinates to image pixels
        x1 = int((xc - box_w / 2) * width)
        y1 = int((yc - box_h / 2) * height)
        x2 = int((xc + box_w / 2) * width)
        y2 = int((yc + box_h / 2) * height)

        name = CLASS_NAMES[class_id]

        cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(
            image, name, (x1, max(y1 - 8, 20)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2
        )

    return image


def draw_predictions(image, result):
    """Draw the model's predicted boxes in red."""

    for box in result.boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())

        class_id = int(box.cls[0])
        confidence = float(box.conf[0])

        name = CLASS_NAMES[class_id]
        label = f"{name} {confidence:.2f}"

        cv2.rectangle(image, (x1, y1), (x2, y2), (0, 0, 255), 2)
        cv2.putText(
            image, label, (x1, max(y1 - 8, 20)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2
        )

    return image


for image_name in image_names:

    image_path = IMAGE_DIR / image_name
    label_path = LABEL_DIR / (Path(image_name).stem + ".txt")

    image = cv2.imread(str(image_path))

    if image is None:
        print(f"Image not found: {image_name}")
        continue

    # Make two copies so we can compare them side by side
    ground_truth_image = image.copy()
    prediction_image = image.copy()

    ground_truth_image = draw_ground_truth(
        ground_truth_image, label_path
    )

    # Run YOLO prediction
    results = model.predict(
        source=image_path,
        imgsz=416,
        conf=0.10,
        device=0,
        verbose=False
    )

    prediction_image = draw_predictions(
        prediction_image, results[0]
    )

    # Add headings
    cv2.putText(
        ground_truth_image, "GROUND TRUTH",
        (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
        0.8, (0, 255, 0), 2
    )

    cv2.putText(
        prediction_image, "YOLO PREDICTIONS",
        (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
        0.8, (0, 0, 255), 2
    )

    # Join both images horizontally
    comparison = cv2.hconcat([
        ground_truth_image,
        prediction_image
    ])

    output_path = OUTPUT_DIR / image_name
    cv2.imwrite(str(output_path), comparison)

    print(f"Saved comparison: {image_name}")

print("\nComparison completed.")
print(f"Results saved in: {OUTPUT_DIR}")
