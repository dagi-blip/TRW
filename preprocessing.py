
from torchvision import transforms
from PIL import Image
from pathlib import Path
from torchvision.transforms import ToPILImage
import torch



# 1. PREPROCESSING AND AUGMENTATION

# Preprocessing and augmentation for training images
train_transform = transforms.Compose([
    transforms.Resize((224, 224)),

    transforms.RandomHorizontalFlip(p=0.5),

    transforms.RandomRotation(
        degrees=15,
        fill=(124, 116, 104)
    ),

    transforms.ColorJitter(
        brightness=0.2,
        contrast=0.2,
        saturation=0.2
    ),

    transforms.ToTensor(),

    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# Preprocessing for validation and testing images
eval_transform = transforms.Compose([
    transforms.Resize((224, 224)),

    transforms.ToTensor(),

    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


print("Training and evaluation transformations created successfully!")



# 2. TEST PREPROCESSING ON ONE IMAGE

# Find one image from the training dataset
image_path = next(
    Path("dataset_clean/train").rglob("*.JPG")
)

# Open the original image
image = Image.open(image_path)

print("Original image size:", image.size)
print("Original image mode:", image.mode)

# Apply preprocessing
processed_image = train_transform(image)

print("Processed image shape:", processed_image.shape)
print("Processed image data type:", processed_image.dtype)



# 3. VISUALIZE DATA AUGMENTATION

# Load one original training image
image_path = next(
    Path("dataset_clean/train").rglob("*.JPG")
)

image = Image.open(image_path).convert("RGB")

# Convert normalized tensor back into a displayable image
to_pil = ToPILImage()

mean = torch.tensor(
    [0.485, 0.456, 0.406]
).view(3, 1, 1)

std = torch.tensor(
    [0.229, 0.224, 0.225]
).view(3, 1, 1)

output_folder = Path("augmentation_examples")
output_folder.mkdir(exist_ok=True)

# Save the original image
image.save(output_folder / "original.jpg")

# Generate and save four augmented versions
for i in range(4):

    augmented = train_transform(image)

    # Reverse normalization for visualization
    augmented = augmented * std + mean
    augmented = augmented.clamp(0, 1)

    to_pil(augmented).save(
        output_folder / f"augmented_{i+1}.jpg"
    )

print("Five example images saved successfully!")
