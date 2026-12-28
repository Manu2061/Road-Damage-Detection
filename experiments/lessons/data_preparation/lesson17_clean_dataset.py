
import os
import shutil
import xml.etree.ElementTree as ET

# Original dataset paths
XML_DIR = r"C:\Users\acer\.cache\kagglehub\datasets\musfequa\india-road-damage\versions\1\India\train\annotations\xmls"

IMAGE_DIR = r"C:\Users\acer\.cache\kagglehub\datasets\musfequa\india-road-damage\versions\1\India\train\images"

# New clean dataset folders
CLEAN_IMAGE_DIR = "dataset/clean/images/train"
CLEAN_LABEL_DIR = "dataset/clean/labels/train"

os.makedirs(CLEAN_IMAGE_DIR, exist_ok=True)
os.makedirs(CLEAN_LABEL_DIR, exist_ok=True)

# Four selected classes
class_mapping = {
    "D00": 0,
    "D10": 1,
    "D20": 2,
    "D40": 3
}

copied = 0
excluded = 0
empty_images = 0

for xml_file in os.listdir(XML_DIR):

    if not xml_file.endswith(".xml"):
        continue

    xml_path = os.path.join(XML_DIR, xml_file)

    root = ET.parse(xml_path).getroot()

    filename = root.findtext("filename")

    if not filename:
        excluded += 1
        continue

    image_path = os.path.join(IMAGE_DIR, filename)

    if not os.path.exists(image_path):
        excluded += 1
        continue

    objects = root.findall("object")

    # Identify all classes in this image
    classes = {
        obj.findtext("name")
        for obj in objects
    }

    # Exclude images containing unsupported classes
    if classes - set(class_mapping.keys()):
        excluded += 1
        continue

    # Read image dimensions
    size = root.find("size")

    image_width = int(size.findtext("width"))
    image_height = int(size.findtext("height"))

    yolo_labels = []

    valid_image = True

    for obj in objects:

        class_name = obj.findtext("name")

        bbox = obj.find("bndbox")

        xmin = float(bbox.findtext("xmin"))
        ymin = float(bbox.findtext("ymin"))
        xmax = float(bbox.findtext("xmax"))
        ymax = float(bbox.findtext("ymax"))

        # Check bounding box coordinates
        if not (
            0 <= xmin < xmax <= image_width
            and 0 <= ymin < ymax <= image_height
        ):
            valid_image = False
            break

        x_center = ((xmin + xmax) / 2) / image_width
        y_center = ((ymin + ymax) / 2) / image_height

        width = (xmax - xmin) / image_width
        height = (ymax - ymin) / image_height

        class_id = class_mapping[class_name]

        line = (
            f"{class_id} "
            f"{x_center:.6f} "
            f"{y_center:.6f} "
            f"{width:.6f} "
            f"{height:.6f}"
        )

        yolo_labels.append(line)

    if not valid_image:
        excluded += 1
        continue

    # Copy image
    shutil.copy2(
        image_path,
        os.path.join(CLEAN_IMAGE_DIR, filename)
    )

    # Save YOLO annotation
    label_filename = os.path.splitext(filename)[0] + ".txt"

    label_path = os.path.join(CLEAN_LABEL_DIR, label_filename)

    with open(label_path, "w") as file:
        file.write("\n".join(yolo_labels))

    copied += 1

    if not objects:
        empty_images += 1

print("\nCLEAN DATASET CREATED")
print("---------------------")
print("Total copied images:", copied)
print("Excluded images:", excluded)
print("Background images:", empty_images)
print("Output image folder:", CLEAN_IMAGE_DIR)
print("Output label folder:", CLEAN_LABEL_DIR)
