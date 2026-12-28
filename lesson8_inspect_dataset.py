
from pathlib import Path

dataset_path = Path(
    r"C:\Users\acer\.cache\kagglehub\datasets\musfequa\india-road-damage\versions\1"
)

print("Dataset exists:", dataset_path.exists())
print("\nMain folders and files:")

for item in dataset_path.iterdir():
    print(item.name, "(Folder)" if item.is_dir() else "(File)")

# Count image and annotation files
image_extensions = {".jpg", ".jpeg", ".png"}
xml_files = list(dataset_path.rglob("*.xml"))
txt_files = list(dataset_path.rglob("*.txt"))
image_files = [
    p for p in dataset_path.rglob("*")
    if p.is_file() and p.suffix.lower() in image_extensions
]

print("\nDataset statistics:")
print("Total images:", len(image_files))
print("XML annotations:", len(xml_files))
print("TXT annotations:", len(txt_files))

print("\nSample image paths:")
for path in image_files[:5]:
    print(path)

print("\nSample XML paths:")
for path in xml_files[:5]:
    print(path)
