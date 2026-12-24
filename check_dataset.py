from pathlib import Path

dataset_path = (
    Path.home() / "Downloads" / "PlantVillage dataset" / "color"
)

print("Dataset exists:", dataset_path.exists())

print("\nNumber of disease folders:",
      len(list(dataset_path.iterdir())))

print("\nAvailable disease folders:")

for folder in sorted(dataset_path.iterdir()):
    print(folder.name)