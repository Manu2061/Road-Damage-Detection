
import os
import xml.etree.ElementTree as ET

# Replace with your actual annotation folder
xml_folder = r"C:\Users\acer\.cache\kagglehub\datasets\musfequa\india-road-damage\versions\1\India\train\annotations\xmls"
for filename in os.listdir(xml_folder):
    if not filename.endswith(".xml"):
        continue

    path = os.path.join(xml_folder, filename)

    try:
        tree = ET.parse(path)
        root = tree.getroot()

        objects = root.findall("object")

        if len(objects) > 0:
            print("Found:", filename)
            print("Number of objects:", len(objects))

            for obj in objects:
                print("Class:", obj.findtext("name"))

                box = obj.find("bndbox")

                if box is not None:
                    print("xmin:", box.findtext("xmin"))
                    print("ymin:", box.findtext("ymin"))
                    print("xmax:", box.findtext("xmax"))
                    print("ymax:", box.findtext("ymax"))

            break

    except ET.ParseError:
        continue
