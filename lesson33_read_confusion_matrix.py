
import cv2

# Read the confusion matrix generated during validation.
image_path = r"C:\Users\acer\OneDrive\Desktop\runs\detect\val\confusion_matrix.png"

image = cv2.imread(image_path)

if image is None:
    print("Could not find the confusion matrix image.")
else:
    # Resize it to fit your screen.
    height, width = image.shape[:2]
    resized = cv2.resize(image, (width * 2, height * 2))

    cv2.imshow("Confusion Matrix", resized)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
