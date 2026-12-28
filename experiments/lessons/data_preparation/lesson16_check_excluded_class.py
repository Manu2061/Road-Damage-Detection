
import os
import xml.etree.ElementTree as ET

XML_DIR = r"C:\Users\acer\.cache\kagglehub\datasets\musfequa\india-road-damage\versions\1\India\train\annotations\xmls"

selected_classes = {"D00", "D10", "D20", "D40"}

original_empty = 0
only_excluded = 0
mixed_classes = 0
selected_only = 0

for filename in os.listdir(XML_DIR):

    if not filename.endswith(".xml"):
        continue

    root = ET.parse(os.path.join(XML_DIR, filename)).getroot()

    classes = {
        obj.findtext("name")
        for obj in root.findall("object")
    }

    if not classes:
        original_empty += 1

    elif not classes.intersection(selected_classes):
        only_excluded += 1

    elif classes - selected_classes:
        mixed_classes += 1

    else:
        selected_only += 1

print("Originally empty XML:", original_empty)
print("Only excluded classes:", only_excluded)
print("Mixed selected and excluded classes:", mixed_classes)
print("Selected classes only:", selected_only)
