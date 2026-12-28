
from ultralytics import YOLO
from pathlib import Path

# Load the best model from Lesson 44.
model = YOLO(
    r"C:\Users\acer\OneDrive\Desktop\runs\detect\runs\detect\road_damage_continue\weights\best.pt"
)

# Get validation images from the dataset.
# Testing multiple images gives us a better picture than testing only one.
image_folder = Path("dataset/yolo/images/val")
image_paths = sorted(image_folder.glob("*.jpg"))[:10]

print("Total images selected:", len(image_paths))

if not image_paths:
    print("No JPG images found in the validation folder.")

else:
    # Run prediction on all selected images.
    # A lower threshold helps us inspect possible weak detections.
    results = model.predict(
        source=[str(path) for path in image_paths],
        imgsz=416,
        conf=0.10,
        device=0,
        save=True,
        project="runs/detect",
        name="lesson46_multiple_predictions"
    )

    # Display the number of detections for each image.
    for path, result in zip(image_paths, results):
        count = 0 if result.boxes is None else len(result.boxes)

        print(f"\nImage: {path.name}")
        print("Detections:", count)

        if count > 0:
            for box in result.boxes:
                class_id = int(box.cls[0])
                confidence = float(box.conf[0])

                print(
                    f"  {model.names[class_id]} "
                    f"| Confidence: {confidence:.2%}"
                )
