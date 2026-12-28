
import cv2
from pathlib import Path

# Use validation images, not training images.
image_folder = Path("dataset/yolo/images/val")
label_folder = Path("dataset/yolo/labels/val")

# Class 2 = Alligator Crack
# Class 3 = Pothole
target_classes = {"2", "3"}

inspected = 0

for label_file in label_folder.glob("*.txt"):
    with open(label_file, "r") as file:
        lines = file.readlines()

    # Select images containing either target class.
    selected = [
        line for line in lines
        if line.strip() and line.split()[0] in target_classes
    ]

    if not selected:
        continue

    image_path = image_folder / (label_file.stem + ".jpg")
    image = cv2.imread(str(image_path))

    if image is None:
        continue

    height, width = image.shape[:2]

    for line in selected:
        class_id, xc, yc, bw, bh = map(float, line.split())

        x1 = int((xc - bw / 2) * width)
        y1 = int((yc - bh / 2) * height)
        x2 = int((xc + bw / 2) * width)
        y2 = int((yc + bh / 2) * height)

        name = "Alligator Crack" if int(class_id) == 2 else "Pothole"

        cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(
            image, name, (x1, max(y1 - 10, 20)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2
        )

    inspected += 1
    print("Inspecting:", image_path.name)

    cv2.imshow("Alligator Crack and Pothole Labels", image)

    if cv2.waitKey(0) == ord("q"):
        break

cv2.destroyAllWindows()
print("Images inspected:", inspected)
