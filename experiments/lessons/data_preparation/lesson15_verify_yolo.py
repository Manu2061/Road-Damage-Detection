
import os

LABEL_DIR = "dataset/labels/train"

total_files = 0
empty_files = 0
invalid_lines = 0
class_counts = {0: 0, 1: 0, 2: 0, 3: 0}

for filename in os.listdir(LABEL_DIR):

    if not filename.endswith(".txt"):
        continue

    total_files += 1
    path = os.path.join(LABEL_DIR, filename)

    with open(path, "r") as file:
        lines = file.readlines()

    if not lines:
        empty_files += 1

    for line in lines:
        values = line.strip().split()

        if len(values) != 5:
            invalid_lines += 1
            continue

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

print("Total label files:", total_files)
print("Empty label files:", empty_files)
print("Invalid annotation lines:", invalid_lines)

print("\nClass distribution:")

for class_id, count in class_counts.items():
    print(f"Class {class_id}: {count}")

# Inspect one sample
sample_path = os.path.join(LABEL_DIR, "India_000005.txt")

print("\nSample label:")
with open(sample_path, "r") as file:
    print(file.read())
