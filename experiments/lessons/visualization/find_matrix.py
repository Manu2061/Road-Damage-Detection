
from pathlib import Path

# Check the validation results folder for confusion matrix files.
folder = Path(
    r"C:\Users\acer\OneDrive\Desktop\runs\detect\val"
)

print("Available confusion matrix files:")

for file in folder.glob("confusion_matrix*"):
    print(file.name)
