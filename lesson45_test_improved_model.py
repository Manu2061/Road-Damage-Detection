
from ultralytics import YOLO
from pathlib import Path

# Load the best weights from our latest training experiment.
# These weights achieved the current best validation mAP50.
model = YOLO(
    r"C:\Users\acer\OneDrive\Desktop\runs\detect\runs\detect\road_damage_continue\weights\best.pt"
)

# Select one validation image.
# Using validation data lets us compare predictions with known annotations.
image_path = "dataset/yolo/images/val/India_000005.jpg"

# Check that the image exists before running prediction.
if not Path(image_path).exists():
    print("Image not found:", image_path)

else:
    # Run object detection on the selected road image.
    # Confidence 0.25 filters out predictions below 25% confidence.
    results = model.predict(
        source=image_path,
        imgsz=416,
        conf=0.25,
        device=0,
        save=True,
        project="runs/detect",
        name="lesson45_predictions"
    )

    # Print every detected class and its confidence score.
    for result in results:
        print("\nDETECTION RESULTS\n")

        if result.boxes is None or len(result.boxes) == 0:
            print("No damage detected.")

        else:
            for box in result.boxes:
                class_id = int(box.cls[0])
                confidence = float(box.conf[0])

                print(
                    f"Class: {model.names[class_id]} "
                    f"| Confidence: {confidence:.2%}"
                )

    print("\nPrediction completed.")
