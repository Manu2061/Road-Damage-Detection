import os
import cv2
import random

IMAGE_DIR = "dataset/clean/images/train"
LABEL_DIR = "dataset/clean/labels/train"

background_images = []

# Find images with empty annotation files
for filename in os.listdir(LABEL_DIR):

    if not filename.endswith(".txt"):
        continue

    label_path = os.path.join(LABEL_DIR, filename)

    with open(label_path, "r") as file:
        content = file.read().strip()

    if content == "":
        image_name = os.path.splitext(filename)[0] + ".jpg"
        image_path = os.path.join(IMAGE_DIR, image_name)

        if os.path.exists(image_path):
            background_images.append(image_path)

print("Total background images:", len(background_images))

# Randomly select 10 images
sample_images = random.sample(
    background_images,
    min(10, len(background_images))
)

for index, image_path in enumerate(sample_images):

    image = cv2.imread(image_path)

    if image is None:
        continue

    print(f"Checking image {index + 1}/10")

    cv2.imshow("Background Image Inspection", image)

    key = cv2.waitKey(0)

    if key == 27:  # ESC key
        break

cv2.destroyAllWindows()

print("Background inspection completed!")
