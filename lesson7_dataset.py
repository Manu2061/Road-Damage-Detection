
import kagglehub

path = kagglehub.dataset_download(
    "musfequa/india-road-damage"
)

print("Dataset downloaded successfully!")
print("Dataset location:", path)
