
import torch
import torch.nn as nn
import torch.optim as optim

# 1. Create a simple CNN
class RoadCNN(nn.Module):

    def __init__(self):
        super().__init__()

        self.conv1 = nn.Conv2d(1, 8, 3, padding=1)
        self.relu = nn.ReLU()
        self.pool = nn.MaxPool2d(2)

        self.fc = nn.Linear(8 * 14 * 14, 2)

    def forward(self, x):

        x = self.conv1(x)
        x = self.relu(x)
        x = self.pool(x)

        x = torch.flatten(x, start_dim=1)
        x = self.fc(x)

        return x


# 2. Create model
model = RoadCNN()

# 3. Create sample training images
images = torch.randn(10, 1, 28, 28)

# 4. Create correct labels
labels = torch.tensor([0, 1, 0, 1, 0, 1, 0, 1, 0, 1])

# 5. Define loss function
criterion = nn.CrossEntropyLoss()

# 6. Define optimizer
optimizer = optim.SGD(model.parameters(), lr=0.01)

# 7. Training loop
for epoch in range(10):

    # Clear previous gradients
    optimizer.zero_grad()

    # Make predictions
    outputs = model(images)

    # Calculate error
    loss = criterion(outputs, labels)

    # Calculate gradients
    loss.backward()

    # Update model weights
    optimizer.step()

    print(
        f"Epoch [{epoch+1}/10], "
        f"Loss: {loss.item():.4f}"
    )

print("\nLearned convolution weights:")
print(model.conv1.weight.data[0])

print("\nLearned fully connected weights:")
print(model.fc.weight.data[0][:10])

print("Training completed!")
