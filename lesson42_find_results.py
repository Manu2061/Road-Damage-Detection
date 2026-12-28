
from pathlib import Path

# This is the main folder where our previous YOLO experiments
# were saved. We will search inside it instead of assuming
# the exact location of the training results.
search_folder = Path(
    r"C:\Users\acer\OneDrive\Desktop\runs"
)

# Check whether the main runs folder exists before searching.
if not search_folder.exists():
    print("Runs folder does not exist:", search_folder)

else:
    print("\nSearching for training results...\n")

    # Search all subfolders for files named results.csv.
    # rglob() searches recursively, including nested folders.
    results_files = list(search_folder.rglob("results.csv"))

    if not results_files:
        print("No results.csv files found.")

    else:
        print("Training results files found:\n")

        # Display each matching file's full location.
        # This helps us identify the results from Lesson 31.
        for file_path in results_files:
            print(file_path)
