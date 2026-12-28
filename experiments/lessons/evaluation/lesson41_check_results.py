from pathlib import Path
import csv

# Read the training results produced by Lesson 31.
results_file = Path(
    r"C:\Users\acer\OneDrive\Desktop\runs\detect\runs\detect\road_damage_5epoch\results.csv"
)

if not results_file.exists():
    print("Results file not found:", results_file)
else:
    with open(results_file, "r", newline="") as file:
        reader = csv.DictReader(file)

        print("\nTRAINING HISTORY\n")

        for row in reader:
            # Display the most important training and validation metrics.
            print(
                "Epoch:", row.get("epoch"),
                "| Box loss:", row.get("train/box_loss"),
                "| Class loss:", row.get("train/cls_loss"),
                "| mAP50:", row.get("metrics/mAP50(B)")
            )