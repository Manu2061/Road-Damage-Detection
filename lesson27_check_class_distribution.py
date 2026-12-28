
import os
from collections import Counter

# YOLO label folders
LABEL_DIRS = {
    "Train": "dataset/yolo/labels/train",
    "Validation": "dataset/yolo/labels/val"
}

# Class names corresponding to YOLO class IDs
CLASS_NAMES = {
    0: "Longitudinal Crack",
    1: "Transverse Crack",
    2: "Alligator Crack",
    3: "Pothole"
}

# Read and count all annotated objects
for split, label_dir in LABEL_DIRS.items():

    counts = Counter()
    empty_files = 0

    for filename in os.listdir(label_dir):

        if not filename.endswith(".txt"):
            continue

        label_path = os.path.join(label_dir, filename)

        with open(label_path, "r") as file:
            lines = file.readlines()

        # Empty label means no annotated damage
        if not lines:
            empty_files += 1
            continue

        # Count each object's class ID
        for line in lines:
            class_id = int(line.split()[0])
            counts[class_id] += 1

    print(f"\n{split.upper()} DISTRIBUTION")
    print("--------------------------")

    for class_id, class_name in CLASS_NAMES.items():
        print(f"{class_name}: {counts[class_id]}")

    print("Total objects:", sum(counts.values()))
    print("Background images:", empty_files)
