
import os

BASE_DIR = "dataset/yolo"

for split in ["train", "val"]:

    image_dir = os.path.join(BASE_DIR, "images", split)
    label_dir = os.path.join(BASE_DIR, "labels", split)

    images = [
        f for f in os.listdir(image_dir)
        if f.lower().endswith((".jpg", ".jpeg", ".png"))
    ]

    labels = [
        f for f in os.listdir(label_dir)
        if f.lower().endswith(".txt")
    ]

    image_stems = {
        os.path.splitext(f)[0] for f in images
    }

    label_stems = {
        os.path.splitext(f)[0] for f in labels
    }

    missing_labels = image_stems - label_stems
    missing_images = label_stems - image_stems

    print(f"\n{split.upper()} DATASET")
    print("----------------------")
    print("Images:", len(images))
    print("Labels:", len(labels))
    print("Missing labels:", len(missing_labels))
    print("Missing images:", len(missing_images))

    if not missing_labels and not missing_images:
        print("Status: PASSED")
    else:
        print("Status: FAILED")
