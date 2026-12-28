
import os

IMAGE_DIR = "dataset/clean/images/train"
LABEL_DIR = "dataset/clean/labels/train"

class_names = {
    0: "D00 - Longitudinal crack",
    1: "D10 - Transverse crack",
    2: "D20 - Alligator crack",
    3: "D40 - Pothole"
}

image_files = {
    os.path.splitext(f)[0]
    for f in os.listdir(IMAGE_DIR)
    if f.lower().endswith((".jpg", ".jpeg", ".png"))
}

label_files = {
    os.path.splitext(f)[0]
    for f in os.listdir(LABEL_DIR)
    if f.lower().endswith(".txt")
}

missing_labels = image_files - label_files
missing_images = label_files - image_files

empty_labels = 0
invalid_lines = 0
class_counts = {i: 0 for i in class_names}

for filename in os.listdir(LABEL_DIR):

    if not filename.endswith(".txt"):
        continue

    path = os.path.join(LABEL_DIR, filename)

    with open(path, "r") as file:
        lines = file.readlines()

    if not lines:
        empty_labels += 1

    for line in lines:

        values = line.strip().split()

        if len(values) != 5:
            invalid_lines += 1
            continue

        try:
            class_id = int(values[0])
            x, y, w, h = map(float, values[1:])

            if class_id not in class_counts:
                invalid_lines += 1
                continue

            if not (
                0 <= x <= 1
                and 0 <= y <= 1
                and 0 < w <= 1
                and 0 < h <= 1
            ):
                invalid_lines += 1
                continue

            class_counts[class_id] += 1

        except ValueError:
            invalid_lines += 1

print("CLEAN DATASET VERIFICATION")
print("--------------------------")

print("Images:", len(image_files))
print("Labels:", len(label_files))
print("Missing labels:", len(missing_labels))
print("Missing images:", len(missing_images))
print("Empty labels:", empty_labels)
print("Invalid annotation lines:", invalid_lines)

print("\nDamage distribution:")

for class_id, count in class_counts.items():
    print(class_names[class_id], ":", count)
