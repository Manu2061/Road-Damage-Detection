
import os
import xml.etree.ElementTree as ET

xml_folder = r"C:\Users\acer\.cache\kagglehub\datasets\musfequa\india-road-damage\versions\1\India\train\annotations\xmls"

classes = set()

for filename in os.listdir(xml_folder):
    if not filename.endswith(".xml"):
        continue

    path = os.path.join(xml_folder, filename)
    root = ET.parse(path).getroot()

    for obj in root.findall("object"):
        name = obj.findtext("name")

        if name:
            classes.add(name)

print("Unique damage classes:")

for class_name in sorted(classes):
    print(class_name)
