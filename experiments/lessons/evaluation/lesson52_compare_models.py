
from ultralytics import YOLO
from pathlib import Path

# Paths to the two trained models.
old_model_path = r"C:\Users\acer\OneDrive\Desktop\runs\detect\runs\detect\road_damage_continue\weights\best.pt"

new_model_path = r"C:\Users\acer\OneDrive\Desktop\runs\detect\runs\road_damage\lesson51_20epochs\weights\best.pt"

# Folder containing the same 5 test images.
image_folder = Path("experiments/assets/comparison_images")
# Create separate output folders for each model.
output_folder = Path("runs/model_comparison")

# Load both models.
old_model = YOLO(old_model_path)
new_model = YOLO(new_model_path)

# Find the test images.
images = list(image_folder.glob("*.*"))

if not images:
    raise FileNotFoundError("No images found in comparison_images.")

print("Number of test images:", len(images))

# Run both models on exactly the same images.
for image_path in images:

    print("\nIMAGE:", image_path.name)

    for model_name, model in [
        ("OLD MODEL", old_model),
        ("NEW MODEL", new_model)
    ]:

        results = model.predict(
            source=str(image_path),
            imgsz=416,
            conf=0.10,
            device=0,
            verbose=False
        )

        result = results[0]

        print("\n", model_name)
        print("Detections:", len(result.boxes))

        for box in result.boxes:
            class_id = int(box.cls[0])
            confidence = float(box.conf[0]) * 100

            print(
                model.names[class_id],
                "-",
                round(confidence, 2),
                "%"
            )

        # Save the annotated image separately for each model.
        save_folder = output_folder / model_name.lower().replace(" ", "_")
        save_folder.mkdir(parents=True, exist_ok=True)

        result.save(filename=str(save_folder / image_path.name))

print("\nComparison completed.")
