# CECS 456 Final Project

## Tomato Leaf Disease Classification

This project compares two convolutional neural networks using
PlantVillage images of healthy tomato leaves, early blight,
and late blight.

## Author

Carlos De Orta

## Resolution Comparison

We compared 64x64 and 128x128 images using SimpleCNN
and DeepCNN with seed 42, 20 epochs, and the same
training, validation, and test splits.

| Model | Resolution | Val Accuracy at Best Loss | Best Val Loss |
|---|---|---:|---:|
| SimpleCNN | 64x64 | 95.83% | 0.0949 |
| SimpleCNN | 128x128 | 96.30% | 0.0967 |
| DeepCNN | 64x64 | 97.92% | 0.0572 |
| DeepCNN | 128x128 | 98.38% | 0.0691 |

Checkpoints were selected using the lowest validation loss.

The 128x128 runs achieved slightly higher validation
accuracy, while the 64x64 runs achieved lower validation
loss. This comparison covers one seed.

[View the resolution comparison graph](outputs/figures/resolution_comparison.png)
## Setup and Reproduction

### Install dependencies

Create and activate a Python virtual environment, then install the dependencies.

    python3 -m venv .venv
    source .venv/bin/activate
    python -m pip install -r requirements.txt

### Dataset

This project uses the PlantVillage dataset.

Source: https://github.com/spMohanty/PlantVillage-Dataset

Download the dataset and place the color images in
`data/plantvillage/color/`. Include the following folders.

- Tomato___healthy
- Tomato___Early_blight
- Tomato___Late_blight

Copy `leaf_grouping/leaf-map.json` from the dataset repository
to `data/plantvillage/leaf-map.json`.

### Train the models

    python train.py --model simple --epochs 20 --seed 42 --output-dir outputs/simple
    python train.py --model deep --epochs 20 --seed 42 --output-dir outputs/deep

### Evaluate the models

    python evaluate.py --model simple
    python evaluate.py --model deep

### Generate figures and error analysis

    python plot_results.py
    python error_analysis.py

### Additional experiments

The seed experiments used seeds 43 and 44 with both models.
The resolution experiments used 128x128 images with seed 42.

    python summarize_seeds.py
    python plot_resolution.py

Trained weights and the dataset are excluded from Git.
Train the models before running evaluation or error analysis.
