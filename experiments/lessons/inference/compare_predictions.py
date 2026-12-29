
import cv2
from ultralytics import YOLO

# Load the trained YOLO model
model = YOLO(
    r"C:\Users\acer\OneDrive\Desktop\runs\detect"
    r"\runs\detect\road_damage_test\weights\best.pt"
)

# Select one validation image
image_path = "dataset/yolo/images/val/India_000005.jpg"

# Load the original image
image = cv2.imread(image_path)

# Make a copy for drawing ground-truth boxes
ground_truth = image.copy()

# Read the actual YOLO annotations
label_path = "dataset/yolo/labels/val/India_000005.txt"

height, width = image.shape[:2]

with open(label_path, "r") as file:
    for line in file:
        class_id, xc, yc, bw, bh = map(float, line.split())

        # Convert normalized YOLO coordinates to pixels
        x1 = int((xc - bw / 2) * width)
        y1 = int((yc - bh / 2) * height)
        x2 = int((xc + bw / 2) * width)
        y2 = int((yc + bh / 2) * height)

        # Draw the correct bounding box in green
        cv2.rectangle(
            ground_truth, (x1, y1), (x2, y2), (0, 255, 0), 2
        )

        cv2.putText(
            ground_truth,
            model.names[int(class_id)],
            (x1, max(y1 - 10, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2
        )

# Generate model predictions
results = model.predict(
    source=image_path,
    imgsz=416,
    conf=0.01,
    device=0,
    verbose=False
)

# Draw predicted boxes
predicted = results[0].plot()

# Resize both images to the same dimensions
ground_truth = cv2.resize(ground_truth, (640, 640))
predicted = cv2.resize(predicted, (640, 640))

# Add headings
cv2.putText(ground_truth, "GROUND TRUTH", (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

cv2.putText(predicted, "MODEL PREDICTION", (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

# Display both images side by side
comparison = cv2.hconcat([ground_truth, predicted])

cv2.imshow("Ground Truth vs Prediction", comparison)
cv2.waitKey(0)
cv2.destroyAllWindows()
