
import cv2
import os

IMAGE_DIR = "dataset/clean/images/train"
LABEL_DIR = "dataset/clean/labels/train"

# Choose an image with a pothole annotation
image_name = "India_000005.jpg"

image_path = os.path.join(IMAGE_DIR, image_name)
label_path = os.path.join(
    LABEL_DIR,
    os.path.splitext(image_name)[0] + ".txt"
)

# Load image
image = cv2.imread(image_path)

if image is None:
    print("Image not found!")
    exit()

height, width = image.shape[:2]

# Class names
class_names = {
    0: "Longitudinal Crack",
    1: "Transverse Crack",
    2: "Alligator Crack",
    3: "Pothole"
}

# Read YOLO labels
with open(label_path, "r") as file:
    lines = file.readlines()

# Draw bounding boxes
for line in lines:

    values = line.strip().split()

    class_id = int(values[0])

    x_center, y_center, box_width, box_height = map(
        float, values[1:]
    )

    # Convert normalized coordinates to pixels
    x_center *= width
    y_center *= height
    box_width *= width
    box_height *= height

    xmin = int(x_center - box_width / 2)
    ymin = int(y_center - box_height / 2)
    xmax = int(x_center + box_width / 2)
    ymax = int(y_center + box_height / 2)

    # Draw rectangle
    cv2.rectangle(
        image,
        (xmin, ymin),
        (xmax, ymax),
        (0, 255, 0),
        2
    )

    # Draw class name
    label = class_names[class_id]

    cv2.putText(
        image,
        label,
        (xmin, max(ymin - 10, 20)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (0, 255, 0),
        2
    )

# Display image
cv2.imshow("YOLO Annotation Verification", image)

cv2.waitKey(0)
cv2.destroyAllWindows()
