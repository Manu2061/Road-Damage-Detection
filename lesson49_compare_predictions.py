
from ultralytics import YOLO
from pathlib import Path
import cv2
import random

# Load our best trained model.
model = YOLO(
    r"C:\Users\acer\OneDrive\Desktop\runs\detect\runs\detect\road_damage_continue\weights\best.pt"
)

# Dataset folders.
image_folder = Path("dataset/yolo/images/val")
label_folder = Path("dataset/yolo/labels/val")

# Store comparison images separately from training results.
output_folder = Path("runs/diagnostics/lesson49_comparison")
output_folder.mkdir(parents=True, exist_ok=True)

class_names = {
    0: "Longitudinal",
    1: "Transverse",
    2: "Alligator",
    3: "Pothole"
}

# Find images containing each class.
class_images = {i: [] for i in range(4)}
background_images = []

for label_path in sorted(label_folder.glob("*.txt")):

    lines = label_path.read_text().splitlines()
    image_path = None

    # Find the matching image, regardless of common image extension.
    for extension in [".jpg", ".jpeg", ".png"]:
        candidate = image_folder / (label_path.stem + extension)
        if candidate.exists():
            image_path = candidate
            break

    if image_path is None:
        continue

    found_classes = set()

    for line in lines:
        parts = line.split()

        if len(parts) == 5:
            class_id = int(float(parts[0]))

            if class_id in class_images:
                found_classes.add(class_id)

    if not found_classes:
        background_images.append(image_path)

    for class_id in found_classes:
        class_images[class_id].append(image_path)

# Select a small, balanced sample.
# Three Transverse examples are useful because that class has few samples.
rng = random.Random(42)
selected_images = []

for class_id, count in [(0, 2), (1, 3), (2, 2), (3, 2)]:
    available = [
        path for path in class_images[class_id]
        if path not in selected_images
    ]

    selected = rng.sample(
        available, min(count, len(available))
    )

    selected_images.extend(selected)

# Add two background images to check false detections.
available_backgrounds = [
    path for path in background_images
    if path not in selected_images
]

selected_images.extend(
    rng.sample(
        available_backgrounds,
        min(2, len(available_backgrounds))
    )
)

print("Selected images:", len(selected_images))

# Run predictions on the selected images.
results = model.predict(
    source=[str(path) for path in selected_images],
    imgsz=416,
    conf=0.10,
    device=0,
    verbose=False
)

for image_path, result in zip(selected_images, results):

    image = cv2.imread(str(image_path))

    if image is None:
        print("Could not read:", image_path.name)
        continue

    height, width = image.shape[:2]

    # Draw actual dataset annotations in BLUE.
    label_path = label_folder / (image_path.stem + ".txt")

    if label_path.exists():
        for line in label_path.read_text().splitlines():
            parts = line.split()

            if len(parts) != 5:
                continue

            class_id = int(float(parts[0]))
            x_center, y_center, box_width, box_height = map(
                float, parts[1:]
            )

            # Convert normalized YOLO coordinates into pixel coordinates.
            x1 = int((x_center - box_width / 2) * width)
            y1 = int((y_center - box_height / 2) * height)
            x2 = int((x_center + box_width / 2) * width)
            y2 = int((y_center + box_height / 2) * height)

            cv2.rectangle(
                image, (x1, y1), (x2, y2), (255, 0, 0), 3
            )

            cv2.putText(
                image, "GT: " + class_names[class_id],
                (x1, max(20, y1 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65,
                (255, 0, 0), 2
            )

    # Draw model predictions in GREEN.
    prediction_count = 0

    if result.boxes is not None:
        for box in result.boxes:
            prediction_count += 1

            class_id = int(box.cls[0])
            confidence = float(box.conf[0])
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())

            cv2.rectangle(
                image, (x1, y1), (x2, y2), (0, 255, 0), 3
            )

            cv2.putText(
                image,
                f"Pred: {class_names[class_id]} {confidence:.2f}",
                (x1, min(height - 10, y2 + 22)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65,
                (0, 255, 0), 2
            )

    # Save the comparison image for manual inspection.
    output_path = output_folder / image_path.name
    cv2.imwrite(str(output_path), image)

    print(
        f"{image_path.name}: "
        f"Predicted boxes = {prediction_count}"
    )

print("\nComparison completed.")
print("Open this folder:", output_folder.resolve())
