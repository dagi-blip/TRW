from pathlib import Path

dataset_path = Path("dataset")

for split in ["train", "validation", "test"]:

    split_path = dataset_path / split

    total = 0

    print(f"\n--- {split.upper()} ---")

    for folder in sorted(split_path.iterdir()):

        if folder.is_dir():

            images = list(folder.glob("*.jpg"))

            count = len(images)
            total += count

            print(f"{folder.name}: {count}")

    print("Total images:", total)