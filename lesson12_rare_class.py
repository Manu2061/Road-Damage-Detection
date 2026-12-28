
import os
import xml.etree.ElementTree as ET

xml_folder = r"C:\Users\acer\.cache\kagglehub\datasets\musfequa\india-road-damage\versions\1\India\train\annotations\xmls"

for filename in os.listdir(xml_folder):
    if not filename.endswith(".xml"):
        continue

    path = os.path.join(xml_folder, filename)
    root = ET.parse(path).getroot()

    for obj in root.findall("object"):
        if obj.findtext("name") == "D0w0":
            print("File:", filename)

            box = obj.find("bndbox")

            if box is not None:
                for field in ["xmin", "ymin", "xmax", "ymax"]:
                    print(field, ":", box.findtext(field))

            break
