
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO


# Find the main project directory.
BASE_DIR = Path(__file__).resolve().parent.parent

# Use the selected 20-epoch trained model.
MODEL_PATH = BASE_DIR / "models" / "road_damage_best.pt"


@lru_cache(maxsize=1)
def get_model():
    """
    Load YOLO once and reuse it for future predictions.
    This avoids loading the model every time someone uploads an image.
    """

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"YOLO model not found: {MODEL_PATH}"
        )

    return YOLO(str(MODEL_PATH))


def detect_road_damage(uploaded_file):
    """
    Process an uploaded image and return:
    1. The image with predicted bounding boxes.
    2. A list containing detected classes and confidence scores.
    """

    # Read the uploaded file and convert it into an OpenCV image.
    image_bytes = uploaded_file.read()
    image_array = np.frombuffer(image_bytes, dtype=np.uint8)
    image = cv2.imdecode(image_array, cv2.IMREAD_COLOR)

    if image is None:
        raise ValueError("Invalid or unsupported image.")

    # Run road-damage detection using the trained YOLO model.
    model = get_model()

    results = model.predict(
        source=image,
        imgsz=416,
        conf=0.10,
        device=0,
        verbose=False
    )

    result = results[0]

    # Draw the predicted bounding boxes and class labels.
    annotated_image = result.plot(
        boxes=True,
        labels=True,
        conf=True,
        line_width=4
    )

    # Collect the detected class names and confidence scores.
    detections = []

    if result.boxes is not None:
        for box in result.boxes:
            class_id = int(box.cls[0])
            confidence = float(box.conf[0])

            detections.append({
                "class_name": model.names[class_id],
                "confidence": round(confidence * 100, 2),
            })

    return annotated_image, detections
