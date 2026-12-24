
from pathlib import Path
import random
import shutil

# 1. Original dataset location
source = (
    Path.home() / "Downloads" /
    "PlantVillage dataset" / "color"
)

# 2. Destination for our prepared dataset
destination = Path("dataset")

# 3. Reproducible random splitting
random.seed(42)

# 4. Select our three crops
selected_crops = (
    "Corn_(maize)",
    "Potato",
    "Tomato"
)

# 5. Define our split percentages
train_ratio = 0.70
val_ratio = 0.15

# Check the source folder
if not source.exists():
    raise FileNotFoundError(
        f"Dataset not found: {source}"
    )

# Avoid accidentally overwriting existing data
if destination.exists():
    raise FileExistsError(
        "The dataset folder already exists. "
        "Rename or remove it before running again."
    )

# Create the three main folders
for split in ["train", "validation", "test"]:
    (destination / split).mkdir(
        parents=True,
        exist_ok=True
    )

total_images = 0

# 6. Process each selected disease folder
for class_folder in sorted(source.iterdir()):

    if not class_folder.is_dir():
        continue

    if not class_folder.name.startswith(
        tuple(crop + "___" for crop in selected_crops)
    ):
        continue

    images = [
        file for file in class_folder.iterdir()
        if file.suffix.lower() in
        [".jpg", ".jpeg", ".png"]
    ]

    random.shuffle(images)

    total = len(images)

    train_end = int(total * train_ratio)
    val_end = train_end + int(total * val_ratio)

    train_images = images[:train_end]
    val_images = images[train_end:val_end]
    test_images = images[val_end:]

    # 7. Copy images into their respective folders
    splits = {
        "train": train_images,
        "validation": val_images,
        "test": test_images
    }

    for split, files in splits.items():

        target = destination / split / class_folder.name
        target.mkdir(parents=True, exist_ok=True)

        for file in files:
            shutil.copy2(file, target / file.name)

    total_images += total

    print(
        f"{class_folder.name}: "
        f"Train={len(train_images)}, "
        f"Validation={len(val_images)}, "
        f"Test={len(test_images)}"
    )

print("\nDataset preparation completed!")
print("Total images:", total_images)
print("Dataset location:", destination.resolve())
