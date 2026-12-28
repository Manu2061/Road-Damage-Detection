
import cv2
import os

image_path = r"C:\Users\acer\.cache\kagglehub\datasets\musfequa\india-road-damage\versions\1\India\train\images\India_000005.jpg"

image = cv2.imread(image_path)

if image is None:
    print("Image not found!")
else:
    height, width, channels = image.shape

    print("Image width:", width)
    print("Image height:", height)
    print("Channels:", channels)
