
from pathlib import Path
from collections import defaultdict
import hashlib

dataset_path = Path("dataset_clean")

image_hashes = defaultdict(list)

splits = ["train", "validation", "test"]
extensions = {".jpg", ".jpeg", ".png"}

for split in splits:
    split_path = dataset_path / split

    for image_path in split_path.rglob("*"):
        if image_path.suffix.lower() in extensions:
            with open(image_path, "rb") as file:
                image_hash = hashlib.sha256(file.read()).hexdigest()

            image_hashes[image_hash].append(
                (split, str(image_path))
            )

duplicates_found = False

for image_group in image_hashes.values():
    if len(image_group) > 1:
        duplicates_found = True

        print("\nDuplicate image found:")
        for split, path in image_group:
            print(f"{split}: {path}")

if not duplicates_found:
    print("No exact duplicate images found.")

