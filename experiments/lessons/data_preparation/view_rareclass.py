
import cv2
import xml.etree.ElementTree as ET

base = r"C:\Users\acer\.cache\kagglehub\datasets\musfequa\india-road-damage\versions\1\India\train"

xml_path = base + r"\annotations\xmls\India_006389.xml"
image_path = base + r"\images\India_006389.jpg"

image = cv2.imread(image_path)

if image is None:
    print("Image not found!")
    exit()

root = ET.parse(xml_path).getroot()

for obj in root.findall("object"):
    if obj.findtext("name") == "D0w0":
        box = obj.find("bndbox")

        xmin = int(box.findtext("xmin"))
        ymin = int(box.findtext("ymin"))
        xmax = int(box.findtext("xmax"))
        ymax = int(box.findtext("ymax"))

        cv2.rectangle(
            image,
            (xmin, ymin),
            (xmax, ymax),
            (0, 255, 0),
            2
        )

        cv2.putText(
            image,
            "D0w0",
            (xmin, max(ymin - 10, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2
        )

cv2.imshow("Rare Class Inspection", image)
cv2.waitKey(0)
cv2.destroyAllWindows()
