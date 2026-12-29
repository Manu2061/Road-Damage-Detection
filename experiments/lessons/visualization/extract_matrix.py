
import xml.etree.ElementTree as ET
from pathlib import Path

# Read the normalized confusion matrix.
file_path = Path(
    r"C:\Users\acer\OneDrive\Desktop\runs\detect\val\confusion_matrix_normalized.svg"
)

# Parse the SVG file as XML.
tree = ET.parse(file_path)
root = tree.getroot()

# Extract all visible text labels and values.
print("\nCONFUSION MATRIX CONTENT\n")

for element in root.iter():
    if element.tag.endswith("text") or element.tag.endswith("tspan"):
        value = "".join(element.itertext()).strip()
        if value:
            print(value)
