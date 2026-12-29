import cv2
from pathlib import Path

# Folder paths for training images and labels.
image_folder = Path("dataset/yolo/images/train")
label_folder = Path("dataset/yolo/labels/train")

# Find images containing YOLO class 1 (Transverse Crack).
found = 0

for label_file in label_folder.glob("*.txt"):

    with open(label_file, "r") as file:
        lines = file.readlines()

    # Keep only images that contain Transverse Crack.
    transverse_lines = [
        line for line in lines
        if line.strip() and line.split()[0] == "1"
    ]

    if not transverse_lines:
        continue

    image_path = image_folder / (label_file.stem + ".jpg")
    image = cv2.imread(str(image_path))

    if image is None:
        continue

    height, width = image.shape[:2]

    # Draw the actual annotation boxes in green.
    for line in transverse_lines:
        class_id, xc, yc, bw, bh = map(float, line.split())

        x1 = int((xc - bw / 2) * width)
        y1 = int((yc - bh / 2) * height)
        x2 = int((xc + bw / 2) * width)
        y2 = int((yc + bh / 2) * height)

        cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)

    found += 1

    # Display one annotated image at a time.
    cv2.imshow("Transverse Crack Examples", image)
    print("Image:", image_path.name)
    print("Press any key for the next image. Press Q to stop.")

    key = cv2.waitKey(0)

    if key == ord("q"):
        break

    cv2.destroyAllWindows()

cv2.destroyAllWindows()
print("Images inspected:", found)
