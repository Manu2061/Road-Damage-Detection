
from ultralytics import YOLO

# Load a lightweight pretrained YOLO model
model = YOLO("experiments/assets/yolov8n.pt")

print("YOLO model loaded successfully!")

# Display model information
model.info()



from ultralytics import YOLO

# Load pretrained model
model = YOLO("experiments/assets/yolov8n.pt")

# Detect objects in road image
results = model.predict(
    source="experiments/assets/road.jpg",
    imgsz=416,
    conf=0.25,
    save=True
)

print("Detection completed!")

for result in results:
    print("Detected classes:", result.names)

    for box in result.boxes:
        print("Class ID:", int(box.cls[0]))
        print("Confidence:", float(box.conf[0]))
        print("Coordinates:", box.xyxy[0].tolist())
