
import os
import random
import shutil

IMAGE_DIR = "dataset/clean/images/train"
LABEL_DIR = "dataset/clean/labels/train"

OUTPUT_DIR = "dataset/yolo"

TRAIN_RATIO = 0.80
RANDOM_SEED = 42

random.seed(RANDOM_SEED)

# Get image files
image_files = [
    f for f in os.listdir(IMAGE_DIR)
    if f.lower().endswith((".jpg", ".jpeg", ".png"))
]

# Keep only images that have matching labels
valid_files = []

for image_file in image_files:
    stem = os.path.splitext(image_file)[0]
    label_file = stem + ".txt"

    if os.path.exists(os.path.join(LABEL_DIR, label_file)):
        valid_files.append(image_file)

# Shuffle images randomly
random.shuffle(valid_files)

# Split into training and validation
split_index = int(len(valid_files) * TRAIN_RATIO)

train_files = valid_files[:split_index]
val_files = valid_files[split_index:]

# Create output folders
for folder in [
    "images/train",
    "images/val",
    "labels/train",
    "labels/val"
]:
    os.makedirs(os.path.join(OUTPUT_DIR, folder), exist_ok=True)

# Copy training files
for image_file in train_files:
    stem = os.path.splitext(image_file)[0]
    label_file = stem + ".txt"

    shutil.copy2(
        os.path.join(IMAGE_DIR, image_file),
        os.path.join(OUTPUT_DIR, "images/train", image_file)
    )

    shutil.copy2(
        os.path.join(LABEL_DIR, label_file),
        os.path.join(OUTPUT_DIR, "labels/train", label_file)
    )

# Copy validation files
for image_file in val_files:
    stem = os.path.splitext(image_file)[0]
    label_file = stem + ".txt"

    shutil.copy2(
        os.path.join(IMAGE_DIR, image_file),
        os.path.join(OUTPUT_DIR, "images/val", image_file)
    )

    shutil.copy2(
        os.path.join(LABEL_DIR, label_file),
        os.path.join(OUTPUT_DIR, "labels/val", label_file)
    )

print("DATASET SPLIT COMPLETED")
print("-----------------------")
print("Total images:", len(valid_files))
print("Training images:", len(train_files))
print("Validation images:", len(val_files))
print("Training percentage:", round(len(train_files) / len(valid_files) * 100, 2))
print("Validation percentage:", round(len(val_files) / len(valid_files) * 100, 2))
print("Output folder:", OUTPUT_DIR)
