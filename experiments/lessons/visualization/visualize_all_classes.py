
import os
import cv2

IMAGE_DIR = "dataset/clean/images/train"
LABEL_DIR = "dataset/clean/labels/train"

class_names = {
    0: "Longitudinal Crack",
    1: "Transverse Crack",
    2: "Alligator Crack",
    3: "Pothole"
}

# Find one image for each class
selected_images = {}

for filename in os.listdir(LABEL_DIR):

    if not filename.endswith(".txt"):
        continue

    label_path = os.path.join(LABEL_DIR, filename)

    with open(label_path, "r") as file:
        lines = file.readlines()

    for line in lines:

        values = line.strip().split()

        if len(values) != 5:
            continue

        class_id = int(values[0])

        if class_id not in selected_images:
            selected_images[class_id] = filename

    if len(selected_images) == 4:
        break

# Display one example for each class
for class_id, label_filename in selected_images.items():

    image_name = os.path.splitext(label_filename)[0] + ".jpg"

    image_path = os.path.join(IMAGE_DIR, image_name)
    label_path = os.path.join(LABEL_DIR, label_filename)

    image = cv2.imread(image_path)

    if image is None:
        print("Image not found:", image_name)
        continue

    height, width = image.shape[:2]

    with open(label_path, "r") as file:
        lines = file.readlines()

    for line in lines:

        values = line.strip().split()

        if len(values) != 5:
            continue

        obj_class = int(values[0])

        x, y, w, h = map(float, values[1:])

        x *= width
        y *= height
        w *= width
        h *= height

        xmin = int(x - w / 2)
        ymin = int(y - h / 2)
        xmax = int(x + w / 2)
        ymax = int(y + h / 2)

        cv2.rectangle(
            image,
            (xmin, ymin),
            (xmax, ymax),
            (0, 255, 0),
            2
        )

        cv2.putText(
            image,
            class_names[obj_class],
            (xmin, max(ymin - 10, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2
        )

    print("Displaying:", image_name, "-", class_names[class_id])

    cv2.imshow(class_names[class_id], image)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

print("\nVisual inspection completed!")
