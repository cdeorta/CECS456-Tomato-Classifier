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