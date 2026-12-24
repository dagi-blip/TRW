
from pathlib import Path
from collections import defaultdict
import hashlib
import random
import shutil

source = Path.home() / "Downloads" / "PlantVillage dataset" / "color"
destination = Path("dataset_clean")

random.seed(42)

extensions = {".jpg", ".jpeg", ".png"}
splits = ["train", "validation", "test"]

total_original = 0
total_unique = 0
total_duplicates = 0

for class_folder in sorted(source.iterdir()):

    if not class_folder.is_dir():
        continue

    if not class_folder.name.startswith(
        ("Corn_(maize)", "Potato", "Tomato")
    ):
        continue

    images = sorted(
        p for p in class_folder.iterdir()
        if p.suffix.lower() in extensions
    )

    total_original += len(images)

    # Group identical images using their SHA-256 hash
    unique_images = {}
    
    for image in images:
        with open(image, "rb") as file:
            image_hash = hashlib.sha256(file.read()).hexdigest()

        if image_hash not in unique_images:
            unique_images[image_hash] = image

    unique_images = list(unique_images.values())

    duplicates_removed = len(images) - len(unique_images)
    total_duplicates += duplicates_removed
    total_unique += len(unique_images)

    random.shuffle(unique_images)

    # Split the unique images
    train_end = int(len(unique_images) * 0.70)
    val_end = train_end + int(len(unique_images) * 0.15)

    split_images = {
        "train": unique_images[:train_end],
        "validation": unique_images[train_end:val_end],
        "test": unique_images[val_end:]
    }

    for split, files in split_images.items():
        target_folder = destination / split / class_folder.name
        target_folder.mkdir(parents=True, exist_ok=True)

        for image in files:
            shutil.copy2(image, target_folder / image.name)

    print(
        f"{class_folder.name}: "
        f"Original={len(images)}, "
        f"Unique={len(unique_images)}, "
        f"Duplicates removed={duplicates_removed}, "
        f"Train={len(split_images['train'])}, "
        f"Validation={len(split_images['validation'])}, "
        f"Test={len(split_images['test'])}"
    )

print("\nClean dataset preparation completed!")
print("Original images:", total_original)
print("Unique images:", total_unique)
print("Duplicates removed:", total_duplicates)
print("Dataset location:", destination.resolve())
