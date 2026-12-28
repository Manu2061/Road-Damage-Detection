
# Check our original XML-to-YOLO class mapping.

original_classes = {
    "D00": "Longitudinal Crack",
    "D10": "Transverse Crack",
    "D20": "Alligator Crack",
    "D40": "Pothole"
}

yolo_classes = {
    0: "Longitudinal Crack",
    1: "Transverse Crack",
    2: "Alligator Crack",
    3: "Pothole"
}

print("CLASS MAPPING CHECK\n")

for class_id, (xml_class, yolo_name) in enumerate(
    zip(original_classes.keys(), yolo_classes.values())
):
    print(
        f"{xml_class} -> YOLO {class_id} -> {yolo_name}"
    )

print("\nCheck completed.")
