
from ultralytics import YOLO

model = YOLO("experiments/assets/yolov8n.pt")

# Get class names
names = model.names

print("Total classes:", len(names))

print("Class 0:", names[0])
print("Class 2:", names[2])
print("Class 7:", names[7])

# Print all class names
for class_id, class_name in names.items():
    print(class_id, ":", class_name)
