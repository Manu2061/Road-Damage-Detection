
from pathlib import Path
import xml.etree.ElementTree as ET
from collections import Counter

dataset_path = Path(
    r"C:\Users\acer\.cache\kagglehub\datasets\musfequa\india-road-damage\versions\1\India"
)

xml_files = list(dataset_path.rglob("*.xml"))

class_counts = Counter()
annotated_images = 0
empty_annotations = 0
invalid_files = 0

for xml_file in xml_files:
    try:
        root = ET.parse(xml_file).getroot()

        objects = root.findall("object")

        if objects:
            annotated_images += 1
        else:
            empty_annotations += 1

        for obj in objects:
            name = obj.findtext("name")
            if name:
                class_counts[name] += 1

    except ET.ParseError:
        invalid_files += 1

print("Total XML files:", len(xml_files))
print("Images with objects:", annotated_images)
print("Empty annotations:", empty_annotations)
print("Invalid XML files:", invalid_files)

print("\nDamage class counts:")
for name, count in sorted(class_counts.items()):
    print(name, ":", count)

# Display one actual XML annotation
if xml_files:
    print("\nSample XML:")
    print(ET.tostring(
        ET.parse(xml_files[0]).getroot(),
        encoding="unicode"
    ))
