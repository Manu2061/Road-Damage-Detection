
import os
import xml.etree.ElementTree as ET

# Dataset paths
XML_DIR = r"C:\Users\acer\.cache\kagglehub\datasets\musfequa\india-road-damage\versions\1\India\train\annotations\xmls"

IMAGE_DIR = r"C:\Users\acer\.cache\kagglehub\datasets\musfequa\india-road-damage\versions\1\India\train\images"

LABEL_DIR = "dataset/labels/train"

os.makedirs(LABEL_DIR, exist_ok=True)

# Selected classes and YOLO IDs
class_mapping = {
    "D00": 0,
    "D10": 1,
    "D20": 2,
    "D40": 3
}

converted = 0
skipped = 0

for xml_file in os.listdir(XML_DIR):

    if not xml_file.endswith(".xml"):
        continue

    xml_path = os.path.join(XML_DIR, xml_file)

    tree = ET.parse(xml_path)
    root = tree.getroot()

    filename = root.findtext("filename")

    if not filename:
        skipped += 1
        continue

    image_path = os.path.join(IMAGE_DIR, filename)

    if not os.path.exists(image_path):
        skipped += 1
        continue

    size = root.find("size")

    image_width = int(size.findtext("width"))
    image_height = int(size.findtext("height"))

    yolo_labels = []

    for obj in root.findall("object"):

        class_name = obj.findtext("name")

        # Ignore classes outside our four selected classes
        if class_name not in class_mapping:
            continue

        bbox = obj.find("bndbox")

        xmin = float(bbox.findtext("xmin"))
        ymin = float(bbox.findtext("ymin"))
        xmax = float(bbox.findtext("xmax"))
        ymax = float(bbox.findtext("ymax"))

        # Validate bounding box
        if not (
            0 <= xmin < xmax <= image_width
            and 0 <= ymin < ymax <= image_height
        ):
            continue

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

    # Save labels, including empty files for background images
    label_filename = os.path.splitext(xml_file)[0] + ".txt"
    label_path = os.path.join(LABEL_DIR, label_filename)

    with open(label_path, "w") as file:
        file.write("\n".join(yolo_labels))

    converted += 1

print("Conversion completed!")
print("Converted XML files:", converted)
print("Skipped files:", skipped)
print("Output folder:", LABEL_DIR)
