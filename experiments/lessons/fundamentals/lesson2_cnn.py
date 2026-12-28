
import cv2
import torch
import numpy as np

# 1. Load road image
image = cv2.imread("experiments/assets/road.jpg")

if image is None:
    print("Image not found!")
    exit()

print("Original shape:", image.shape)

# 2. Convert BGR to grayscale
image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

# 3. Resize image
image = cv2.resize(image, (28, 28))

# 4. Normalize pixel values (0 to 1)
image = image / 255.0

# 5. Convert NumPy array to PyTorch tensor
image_tensor = torch.tensor(image, dtype=torch.float32)

# 6. Add channel and batch dimensions
image_tensor = image_tensor.unsqueeze(0).unsqueeze(0)

print("Tensor shape:", image_tensor.shape)
print("Tensor dtype:", image_tensor.dtype)
print("Minimum value:", image_tensor.min().item())
print("Maximum value:", image_tensor.max().item())
