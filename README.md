# Self-Pruning Neural Network using Learnable Gates

## Project Overview

This project implements a **Self-Pruning Neural Network** in PyTorch.
The model automatically learns which connections are important and which can be removed during training.

Instead of manually pruning weights after training, each connection is assigned a learnable gate. These gates are optimized along with model weights.

* Gate value near **1** → Important connection remains active
* Gate value near **0** → Connection is effectively pruned

This helps reduce unnecessary parameters while maintaining classification performance.

---

## Objective

The goal of this project is to:

* Build a custom `PrunableLinear` layer
* Train a neural network using learnable gates
* Apply L1 regularization to encourage sparsity
* Compare different lambda (λ) values
* Analyze trade-off between accuracy and sparsity

---

## Dataset Used

**CIFAR-10**

Contains 60,000 color images in 10 classes:

* Airplane
* Automobile
* Bird
* Cat
* Deer
* Dog
* Frog
* Horse
* Ship
* Truck

Image size: **32 × 32 × 3**

---

## Project Files

```text
project/
│── main.py
│── requirements.txt
│── README.md
│── tradeoff_plot.png
│── training_curves.png
│── gate_distribution.png
│── best_model.pth
│── data/
```

---

## Required Libraries

Install dependencies using:

```bash
pip install -r requirements.txt
```

Contents of `requirements.txt`

```text
torch
torchvision
matplotlib
numpy
```

---

## How to Run

```bash
python main.py
```

The program will:

1. Download CIFAR-10 dataset
2. Train model for multiple lambda values
3. Evaluate test accuracy
4. Measure sparsity level
5. Save graphs
6. Save best model

---

## Model Architecture

```text
Flatten Layer
↓
PrunableLinear (3072 → 512)
↓
BatchNorm + ReLU + Dropout
↓
PrunableLinear (512 → 256)
↓
BatchNorm + ReLU + Dropout
↓
PrunableLinear (256 → 10)
```

---

## Lambda Values Tested

* λ = 0.5
* λ = 1.5
* λ = 3.0

Higher lambda increases sparsity pressure.

---

## Final Results

| Lambda | Accuracy | Sparsity |
| ------ | -------- | -------- |
| 0.5    | 55.92%   | 15.56%   |
| 1.5    | 56.21%   | 44.83%   |
| 3.0    | 56.18%   | 62.60%   |

---

## Best Model

**Lambda = 1.5**

* Accuracy = **56.21%**
* Sparsity = **44.83%**

This provides the best balance between performance and pruning.

---

## Generated Outputs

### 1. tradeoff_plot.png

Shows Accuracy vs Sparsity relationship.

### 2. training_curves.png

Shows accuracy across epochs for each lambda.

### 3. gate_distribution.png

Shows distribution of final gate values.

### 4. best_model.pth

Saved weights of best-performing model.

---

## Why L1 Regularization Works

L1 penalty is applied on sigmoid gate values:

```text
Loss = Classification Loss + λ × Sparsity Loss
```

This pushes unnecessary gates toward zero, creating a sparse network automatically.

---

## Conclusion

This project demonstrates that neural networks can learn sparse connectivity during training using learnable gates.

### Benefits:

* Automatic pruning
* Reduced model size
* Efficient architecture
* Competitive accuracy

---

## Author

sai raj narasimha
---
