
import cv2
import numpy as np

# Read road image
image = cv2.imread("citizenship2.jpeg")

# Check whether image loaded
if image is None:
    print("Image not found!")
else:
    print("Image loaded successfully!")

    # Image dimensions
    print("Shape:", image.shape)
    print("Height:", image.shape[0])
    print("Width:", image.shape[1])
    print("Channels:", image.shape[2])

    # Inspect one pixel
    print("Pixel value:", image[100, 100])

    # Total number of pixels
    print("Total pixels:", image.shape[0] * image.shape[1])

    # Resize image
    resized = cv2.resize(image, (416, 416))

    # Save resized image
    cv2.imwrite("citizenship2_resized.jpeg", resized)

    print("Resized image saved!")
