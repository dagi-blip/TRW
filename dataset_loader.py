
from pathlib import Path
import random

import torch
from torchvision import datasets
from torch.utils.data import DataLoader

from preprocessing import train_transform, eval_transform


# ==========================================
# 1. CONFIGURATION
# ==========================================

DATASET_PATH = Path("dataset_clean")

BATCH_SIZE = 32
RANDOM_SEED = 42

NUM_WORKERS = 0


# ==========================================
# 2. REPRODUCIBILITY
# ==========================================

def seed_worker(worker_id):
    worker_seed = torch.initial_seed() % 2**32
    random.seed(worker_seed)


generator = torch.Generator()
generator.manual_seed(RANDOM_SEED)


# ==========================================
# 3. LOAD AND VALIDATE DATASETS
# ==========================================

def create_datasets():

    required_splits = ["train", "validation", "test"]

    for split in required_splits:

        split_path = DATASET_PATH / split

        if not split_path.is_dir():
            raise FileNotFoundError(
                f"Dataset folder not found: {split_path}"
            )

    train_dataset = datasets.ImageFolder(
        DATASET_PATH / "train",
        transform=train_transform
    )

    validation_dataset = datasets.ImageFolder(
        DATASET_PATH / "validation",
        transform=eval_transform
    )

    test_dataset = datasets.ImageFolder(
        DATASET_PATH / "test",
        transform=eval_transform
    )

    if not train_dataset.classes:
        raise ValueError("No classes found in training dataset.")

    if not train_dataset.samples:
        raise ValueError("Training dataset is empty.")

    if not validation_dataset.samples:
        raise ValueError("Validation dataset is empty.")

    if not test_dataset.samples:
        raise ValueError("Test dataset is empty.")

    # Verify class mappings
    assert train_dataset.class_to_idx == validation_dataset.class_to_idx, \
        "Training and validation class mappings do not match!"

    assert train_dataset.class_to_idx == test_dataset.class_to_idx, \
        "Training and testing class mappings do not match!"

    return train_dataset, validation_dataset, test_dataset


# ==========================================
# 4. CREATE DATA LOADERS
# ==========================================

def create_data_loaders():

    train_dataset, validation_dataset, test_dataset = create_datasets()

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS
    )

    validation_loader = DataLoader(
        validation_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS
    )

    return (
        train_dataset,
        validation_dataset,
        test_dataset,
        train_loader,
        validation_loader,
        test_loader
    )


# ==========================================
# 5. DISPLAY DATASET INFORMATION
# ==========================================

def display_dataset_information(
    train_dataset,
    validation_dataset,
    test_dataset
):

    print("\n========== DATASET INFORMATION ==========")

    print("Number of classes:", len(train_dataset.classes))
    print("Classes:", train_dataset.classes)

    print("\nTraining images:", len(train_dataset))
    print("Validation images:", len(validation_dataset))
    print("Testing images:", len(test_dataset))

    total = (
        len(train_dataset) +
        len(validation_dataset) +
        len(test_dataset)
    )

    print("\nTotal images:", total)


# ==========================================
# 6. TEST DATA LOADER
# ==========================================

if __name__ == "__main__":

    (
        train_dataset,
        validation_dataset,
        test_dataset,
        train_loader,
        validation_loader,
        test_loader
    ) = create_data_loaders()

    display_dataset_information(
        train_dataset,
        validation_dataset,
        test_dataset
    )

    images, labels = next(iter(train_loader))

    print("\n========== BATCH INFORMATION ==========")

    print("Batch image shape:", images.shape)
    print("Batch label shape:", labels.shape)
    print("Image data type:", images.dtype)

    print("\nDataset loader created successfully!")
