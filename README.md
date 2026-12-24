# Crop Disease Classification — TRW Project

## Project title

**Performance Evaluation of Lightweight Convolutional Neural Networks for Edge-Based Crop Disease Diagnostics**

## Overview

This project investigates crop-disease classification using RGB leaf images from the PlantVillage dataset. The selected crops are maize (corn), potato, and tomato, covering 17 classes.

The planned model comparison is between **MobileNetV3-Large** as the lightweight model and **ResNet-50** as a benchmark. Planned evaluation includes accuracy, precision, recall, macro-F1, weighted-F1, per-class results, confusion matrices, model size, parameter count, inference latency, and quantization.

**Current status:** Dataset preparation, preprocessing setup, data loading, and class-imbalance analysis have been completed. Model training and evaluation have not yet started.

## Dataset

The cleaned dataset contains:

| Split | Images | Proportion |
|---|---:|---:|
| Training | 16,898 | 70% |
| Validation | 3,614 | 15% |
| Test | 3,638 | 15% |
| **Total** | **24,150** | **100%** |

The original filtered collection contained 24,164 images. The cleaning process removed 14 exact duplicate files before splitting.

### Download the prepared dataset

The `dataset_clean/` folder is intentionally **not stored in this GitHub repository** because it contains many image files and would make the repository large.

The prepared dataset is shared separately through Google Drive:

**[Open the prepared dataset on Google Drive](https://drive.google.com/drive/folders/1jlSdzgsVsI_Y8rozA_45hOunVqPsQD1W?usp=sharing)**


After downloading the folder from Drive, place `dataset_clean/` in the project root, alongside the Python scripts. Its structure should be:

```text
CNN/
├── dataset_clean/
│   ├── train/
│   │   ├── class_1/
│   │   └── ...
│   ├── validation/
│   │   ├── class_1/
│   │   └── ...
│   └── test/
│       ├── class_1/
│       └── ...
├── augmentation_examples/
├── imbalance_results/
├── prepare_clean_dataset.py
├── check_duplicates.py
├── preprocessing.py
├── dataset_loader.py
├── imbalance.py
└── README.md
```

The actual class folder names are the 17 PlantVillage class names.

## Requirements

The preparation scripts use Python, PyTorch, Torchvision, and Pillow. Install the packages with:

```bash
pip install torch torchvision pillow
```

The development environment previously reported PyTorch `2.16.0+cpu` and Torchvision `0.29.2+cpu`. Record the exact versions used for the final experiments.

## Running the preparation scripts

Run commands from the project root (the folder containing the Python files).

1. Prepare the cleaned dataset, if starting from the original PlantVillage source files:

   ```bash
   python prepare_clean_dataset.py
   ```

   Check the source path configured inside the script before running it on another computer.

2. Check for exact duplicate files:

   ```bash
   python check_duplicates.py
   ```

3. Test preprocessing and generate augmentation examples:

   ```bash
   python preprocessing.py
   ```

4. Load the dataset and inspect a sample batch:

   ```bash
   python dataset_loader.py
   ```

5. Analyze training class distribution and calculate class weights:

   ```bash
   python imbalance.py
   ```

Some scripts use local path assumptions. Check their configured paths when running them on another computer.

## Preprocessing and augmentation

Training images are:
- Resized to 224 × 224 pixels.
- Randomly horizontally flipped with probability 0.5.
- Randomly rotated by up to 15 degrees.
- Color-jittered for brightness, contrast, and saturation.
- Converted to tensors and normalized using ImageNet mean and standard deviation.

Validation and test images are resized, converted to tensors, and normalized without random augmentation.

A preprocessing test confirmed that a 256 × 256 RGB image becomes a float32 tensor with shape `[3, 224, 224]`.

## Class imbalance

Class weights are calculated from the **training split only** using:

`weight = N / (C * class_count)`

where `N` is the number of training images, `C` is the number of classes, and `class_count` is the number of training images in a particular class.

The training split has an imbalance ratio of **35.37:1** between the largest and smallest classes:
- Largest: Tomato Yellow Leaf Curl Virus — 3,749 training images.
- Smallest: Potato healthy — 106 training images.

The class distribution and calculated weights are saved in:

```text
imbalance_results/class_distribution.csv
```

## Methodology notes and limitations

- Random augmentation is applied to training images only. Validation and test transformations are deterministic.
- Keep the test split untouched during model development and hyperparameter selection. Use it for final evaluation.
- Exact duplicate checking does not detect near-duplicates or different photographs of the same leaf.
- PlantVillage images were collected in relatively controlled conditions. Strong results on this dataset alone do not establish performance in real field conditions.
- Class weights should be evaluated during training. A high weight for a rare class may also increase false positives.
- Confirm that normalization matches the exact pretrained weight presets selected for MobileNetV3-Large and ResNet-50.

## Repository contents

This GitHub repository contains the Python scripts, example augmentation images, and class-distribution output. The large `dataset_clean/` folder is excluded through `.gitignore` and is distributed separately through Google Drive.

## Planned next stages

1. Configure pretrained MobileNetV3-Large and ResNet-50.
2. Train both models using the same training split and comparable conditions.
3. Use the validation split for model selection.
4. Evaluate the selected models on the untouched test split.
5. Compare accuracy, precision, recall, macro-F1, weighted-F1, per-class results, and confusion matrices.
6. Measure parameter count, model size, and inference latency on documented hardware.
7. Investigate quantization and measure its effect on model size and accuracy.

No model-training or final evaluation results are reported yet.
