from pathlib import Path

dataset_path = (
    Path.home() / "Downloads" /
    "PlantVillage dataset" / "color"
)

selected_crops = [
    "Corn_(maize)",
    "Potato",
    "Tomato"
]

total_images = 0

for folder in sorted(dataset_path.iterdir()):

    if any(folder.name.startswith(crop + "___")
           for crop in selected_crops):

        images = [
            file for file in folder.iterdir()
            if file.suffix.lower() in
            [".jpg", ".jpeg", ".png"]
        ]

        count = len(images)
        total_images += count

        print(f"{folder.name}: {count} images")

print("\nTotal selected images:", total_images)