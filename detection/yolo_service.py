
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO


# Keep the best trained weights outside the Django source code.
MODEL_PATH = Path(
    r"C:\Users\acer\OneDrive\Desktop\runs\detect"
    r"\runs\detect\road_damage_continue\weights\best.pt"
)


@lru_cache(maxsize=1)
def get_model():
    """
    Load YOLO only once per Django process.

    Reusing the loaded model avoids repeatedly loading
    weights whenever a user uploads an image.
    """

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"YOLO model not found: {MODEL_PATH}"
        )

    return YOLO(str(MODEL_PATH))


def detect_road_damage(uploaded_file):
    """
    Read an uploaded image, run YOLO detection,
    and return an annotated image and detection details.
    """

    # Read uploaded image bytes and decode them with OpenCV.
    image_bytes = uploaded_file.read()

    image_array = np.frombuffer(image_bytes, dtype=np.uint8)
    image = cv2.imdecode(image_array, cv2.IMREAD_COLOR)

    if image is None:
        raise ValueError("Invalid or unsupported image.")

    # Run the trained model.
    # 0.10 is an experimental threshold for inspecting detections.
    model = get_model()

    results = model.predict(
        source=image,
        imgsz=416,
        conf=0.10,
        device=0,
        verbose=False
    )

    result = results[0]

            # Print the number of objects detected by YOLO.
    print("DETECTION COUNT:", len(result.boxes))

    # Print the class name and confidence of each prediction.
    for box in result.boxes:
        print(
            "CLASS:", model.names[int(box.cls[0])],
            "CONFIDENCE:", round(float(box.conf[0]) * 100, 2), "%"
        )


        # Inspect the predicted bounding-box coordinates.
    for box in result.boxes:
        print("BOX COORDINATES:", box.xyxy[0].tolist())
        print("CONFIDENCE:", float(box.conf[0]))
        print("CLASS:", model.names[int(box.cls[0])])

# Check whether the annotated image has been generated.
    # Draw bounding boxes with explicit line thickness and labels.
    annotated_image = result.plot(
    boxes=True,
    labels=True,
    conf=True,
    line_width=4
)

# Save a separate debug image to inspect YOLO's drawing.
    cv2.imwrite("yolo_debug.jpg", annotated_image)
    print("ANNOTATED IMAGE SHAPE:", annotated_image.shape)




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
