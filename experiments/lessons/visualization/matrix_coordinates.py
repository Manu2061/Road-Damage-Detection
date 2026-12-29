
import xml.etree.ElementTree as ET

# Load the normalized confusion matrix.
path = r"C:\Users\acer\OneDrive\Desktop\runs\detect\val\confusion_matrix_normalized.svg"

tree = ET.parse(path)
root = tree.getroot()

# Extract text labels and their SVG coordinates.
for element in root.iter():
    if element.tag.endswith("text") or element.tag.endswith("tspan"):
        value = "".join(element.itertext()).strip()

        if value:
            print(
                "Text:", value,
                "| X:", element.get("x"),
                "| Y:", element.get("y")
            )
