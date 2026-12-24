
from collections import Counter
from pathlib import Path
import csv

import torch

from dataset_loader import create_datasets

train_dataset, validation_dataset, test_dataset = create_datasets()


# 1. GET CLASS DISTRIBUTION

classes = train_dataset.classes
class_counts = Counter(train_dataset.targets)

total_images = len(train_dataset)
num_classes = len(classes)

# Ensure every class has at least one training image
assert all(class_counts[i] > 0 for i in range(num_classes)), \
    "One or more classes have no training images!"



# 2. CALCULATE CLASS WEIGHTS

class_weights = []

print("\n------CLASS DISTRIBUTION ------")

for i, class_name in enumerate(classes):

    count = class_counts[i]

    percentage = (count / total_images) * 100

    weight = total_images / (num_classes * count)

    class_weights.append(weight)

    print(f"\nClass: {class_name}")
    print(f"Images: {count}")
    print(f"Percentage: {percentage:.2f}%")
    print(f"Weight: {weight:.4f}")



# 3. IDENTIFY MOST AND LEAST REPRESENTED

largest_class = max(class_counts, key=class_counts.get)
smallest_class = min(class_counts, key=class_counts.get)

print("\n------ IMBALANCE SUMMARY ------")

print("Most represented class:", classes[largest_class])
print("Images:", class_counts[largest_class])

print("\nLeast represented class:", classes[smallest_class])
print("Images:", class_counts[smallest_class])

imbalance_ratio = (
    class_counts[largest_class] / class_counts[smallest_class]
)

print(f"\nImbalance ratio: {imbalance_ratio:.2f}:1")



# 4. CONVERT WEIGHTS INTO PYTORCH TENSOR


class_weights = torch.tensor(
    class_weights,
    dtype=torch.float32
)

print("\n-------- CLASS WEIGHTS --------")
print(class_weights)



# 5. SAVE RESULTS TO CSV


output_folder = Path("imbalance_results")
output_folder.mkdir(exist_ok=True)

csv_path = output_folder / "class_distribution.csv"

with open(csv_path, "w", newline="", encoding="utf-8") as file:

    writer = csv.writer(file)

    writer.writerow([
        "Class",
        "Training Images",
        "Percentage",
        "Class Weight"
    ])

    for i, class_name in enumerate(classes):

        count = class_counts[i]
        percentage = (count / total_images) * 100
        weight = class_weights[i].item()

        writer.writerow([
            class_name,
            count,
            round(percentage, 2),
            round(weight, 4)
        ])


print("\nResults saved to:", csv_path)
print("\nClass imbalance analysis completed!")
