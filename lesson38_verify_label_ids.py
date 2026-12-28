
from pathlib import Path
from collections import Counter

# Folder containing training labels.
label_folder = Path("dataset/yolo/labels/train")

# Count how many bounding boxes belong to each class.
class_counts = Counter()
invalid_lines = 0

for label_file in label_folder.glob("*.txt"):
    with open(label_file, "r") as file:
        for line in file:
            values = line.strip().split()

            if not values:
                continue

            try:
                class_id = int(float(values[0]))

                # Our dataset should contain only IDs 0, 1, 2 and 3.
                if class_id not in [0, 1, 2, 3]:
                    invalid_lines += 1
                else:
                    class_counts[class_id] += 1

            except ValueError:
                invalid_lines += 1

names = {
    0: "Longitudinal Crack",
    1: "Transverse Crack",
    2: "Alligator Crack",
    3: "Pothole"
}

print("\nACTUAL TRAINING LABEL COUNTS\n")

for class_id, name in names.items():
    print(f"{name}: {class_counts[class_id]}")

print("\nInvalid annotation lines:", invalid_lines)
