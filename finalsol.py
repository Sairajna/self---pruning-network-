# ===============================================================
# SELF-PRUNING NEURAL NETWORK USING LEARNABLE GATES
# ---------------------------------------------------------------
# This project trains a neural network that automatically learns
# which weights are useful and which can be pruned.
#
# Technique Used:
#   - Each weight has a learnable sigmoid gate.
#   - L1 penalty on gates encourages sparsity.
#   - Gates near 0 => connection removed
#   - Gates near 1 => connection retained
#
# Dataset: CIFAR-10
# Framework: PyTorch
# ===============================================================


# ===============================================================
# IMPORT LIBRARIES
# ===============================================================
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms

import matplotlib
matplotlib.use("Agg")   # Use non-GUI backend for saving plots
import matplotlib.pyplot as plt

import numpy as np
import random


# ===============================================================
# GLOBAL SETTINGS
# ===============================================================

# Reproducibility seed
SEED = 42

# Use GPU if available, else CPU
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Number of training epochs
EPOCHS = 20

# Batch size for training
BATCH_SIZE = 128

# Gate threshold:
# Gates below this are considered pruned
THRESHOLD = 0.05

# Lambda values for sparsity regularization
LAMBDAS = [0.50, 1.50, 3.00]


# Fix randomness for reproducible results
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

print("Using Device:", DEVICE)


# ===============================================================
# CUSTOM PRUNABLE LINEAR LAYER
# ===============================================================
class PrunableLinear(nn.Module):
    """
    Fully connected layer with learnable gates.

    Each weight has:
        weight[i,j]
        gate_score[i,j]

    Gate value:
        sigmoid(gate_score)

    Effective weight:
        weight * gate
    """

    def __init__(self, in_features, out_features):
        super().__init__()

        # Normal trainable weights
        self.weight = nn.Parameter(
            torch.randn(out_features, in_features) * 0.02
        )

        # Bias values
        self.bias = nn.Parameter(
            torch.zeros(out_features)
        )

        # Gate scores initialized positive
        # so most gates start open
        self.gate_scores = nn.Parameter(
            torch.ones(out_features, in_features) * 1.5
        )

    def forward(self, x):
        """
        Forward pass:
        Apply sigmoid to gate scores,
        multiply with weights,
        then use linear layer.
        """
        gates = torch.sigmoid(self.gate_scores)

        pruned_weight = self.weight * gates

        return F.linear(x, pruned_weight, self.bias)

    def soft_gates(self):
        """
        Returns detached gate values
        Used for analysis / sparsity measurement.
        """
        return torch.sigmoid(self.gate_scores).detach()


# ===============================================================
# COMPLETE NEURAL NETWORK
# ===============================================================
class Net(nn.Module):
    """
    CIFAR-10 classifier using prunable layers.
    """

    def __init__(self):
        super().__init__()

        self.net = nn.Sequential(

            # Convert image to vector
            nn.Flatten(),

            # Hidden Layer 1
            PrunableLinear(3072, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(0.25),

            # Hidden Layer 2
            PrunableLinear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.25),

            # Output Layer
            PrunableLinear(256, 10)
        )

    def forward(self, x):
        return self.net(x)

    def prunable_layers(self):
        """
        Returns all custom prunable layers.
        """
        for layer in self.modules():
            if isinstance(layer, PrunableLinear):
                yield layer

    def sparsity_loss(self):
        """
        L1 penalty on gates.

        Minimize average gate value so many
        gates move toward zero.
        """
        total = 0
        count = 0

        for layer in self.prunable_layers():
            gates = torch.sigmoid(layer.gate_scores)

            total += gates.sum()
            count += gates.numel()

        return total / count

    def entropy_loss(self):
        """
        Encourage gates to become close to 0 or 1.

        Low entropy means sharper decisions.
        """
        eps = 1e-8
        total = 0
        count = 0

        for layer in self.prunable_layers():
            g = torch.sigmoid(layer.gate_scores)

            entropy = -(g * torch.log(g + eps) +
                        (1 - g) * torch.log(1 - g + eps))

            total += entropy.sum()
            count += g.numel()

        return total / count

    def sparsity(self):
        """
        Percentage of gates below threshold.
        """
        total = 0
        pruned = 0

        for layer in self.prunable_layers():
            g = layer.soft_gates()

            pruned += (g < THRESHOLD).sum().item()
            total += g.numel()

        return 100.0 * pruned / total

    def all_gates(self):
        """
        Return all gate values in one array.
        Used for histogram plotting.
        """
        values = []

        for layer in self.prunable_layers():
            values.append(
                layer.soft_gates().cpu().numpy().ravel()
            )

        return np.concatenate(values)


# ===============================================================
# LOAD CIFAR-10 DATASET
# ===============================================================
def get_data():

    # Training augmentation
    train_tf = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(
            (0.4914, 0.4822, 0.4465),
            (0.2470, 0.2435, 0.2616)
        )
    ])

    # Test preprocessing
    test_tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(
            (0.4914, 0.4822, 0.4465),
            (0.2470, 0.2435, 0.2616)
        )
    ])

    # Download train data
    trainset = torchvision.datasets.CIFAR10(
        root="./data",
        train=True,
        download=True,
        transform=train_tf
    )

    # Download test data
    testset = torchvision.datasets.CIFAR10(
        root="./data",
        train=False,
        download=True,
        transform=test_tf
    )

    # Data loaders
    trainloader = torch.utils.data.DataLoader(
        trainset,
        batch_size=BATCH_SIZE,
        shuffle=True
    )

    testloader = torch.utils.data.DataLoader(
        testset,
        batch_size=256,
        shuffle=False
    )

    return trainloader, testloader


# ===============================================================
# EVALUATE MODEL
# ===============================================================
def evaluate(model, loader):

    model.eval()

    correct = 0
    total = 0

    with torch.no_grad():

        for x, y in loader:

            x = x.to(DEVICE)
            y = y.to(DEVICE)

            output = model(x)

            pred = output.argmax(1)

            correct += (pred == y).sum().item()
            total += y.size(0)

    return 100.0 * correct / total


# ===============================================================
# TRAIN MODEL FOR ONE LAMBDA VALUE
# ===============================================================
def run_lambda(lam, trainloader, testloader):

    print("\nRunning Lambda =", lam)

    model = Net().to(DEVICE)

    # Separate parameters:
    # gates use higher learning rate
    gate_params = []
    other_params = []

    for name, p in model.named_parameters():
        if "gate_scores" in name:
            gate_params.append(p)
        else:
            other_params.append(p)

    optimizer = optim.Adam([
        {"params": other_params, "lr": 1e-3},
        {"params": gate_params, "lr": 1e-2}
    ])

    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=EPOCHS
    )

    criterion = nn.CrossEntropyLoss()

    history = []

    # -----------------------------------------------------------
    # TRAINING LOOP
    # -----------------------------------------------------------
    for epoch in range(1, EPOCHS + 1):

        model.train()

        # Warmup phase:
        # first few epochs train normally
        if epoch <= 3:
            lam_sparse = 0.0
            lam_entropy = 0.0
        else:
            lam_sparse = lam
            lam_entropy = 0.01

        for x, y in trainloader:

            x = x.to(DEVICE)
            y = y.to(DEVICE)

            optimizer.zero_grad()

            output = model(x)

            cls_loss = criterion(output, y)

            sparse_loss = model.sparsity_loss()

            ent_loss = model.entropy_loss()

            total_loss = (
                cls_loss +
                lam_sparse * sparse_loss +
                lam_entropy * ent_loss
            )

            total_loss.backward()
            optimizer.step()

        scheduler.step()

        # Evaluate after each epoch
        acc = evaluate(model, testloader)
        sparse = model.sparsity()

        history.append(acc)

        print(
            f"Epoch {epoch:02d} | "
            f"Accuracy {acc:.2f}% | "
            f"Sparsity {sparse:.2f}%"
        )

    # Final results
    return {
        "lambda": lam,
        "acc": evaluate(model, testloader),
        "sparsity": model.sparsity(),
        "history": history,
        "model": model
    }


# ===============================================================
# SAVE ALL PLOTS
# ===============================================================
def save_outputs(results):

    # -----------------------------------------------------------
    # 1. Accuracy vs Sparsity Tradeoff
    # -----------------------------------------------------------
    plt.figure(figsize=(7, 4))

    for r in results:
        plt.scatter(r["sparsity"], r["acc"], s=90)
        plt.annotate(
            f'λ={r["lambda"]}',
            (r["sparsity"], r["acc"])
        )

    plt.xlabel("Sparsity (%)")
    plt.ylabel("Accuracy (%)")
    plt.title("Accuracy vs Sparsity Tradeoff")
    plt.tight_layout()
    plt.savefig("tradeoff_plot.png")
    plt.close()

    # -----------------------------------------------------------
    # 2. Training Curves
    # -----------------------------------------------------------
    plt.figure(figsize=(7, 4))

    for r in results:
        plt.plot(
            r["history"],
            marker="o",
            label=f'λ={r["lambda"]}'
        )

    plt.xlabel("Epoch")
    plt.ylabel("Accuracy (%)")
    plt.title("Training Curves")
    plt.legend()
    plt.tight_layout()
    plt.savefig("training_curves.png")
    plt.close()

    # -----------------------------------------------------------
    # 3. Gate Histogram of Best Model
    # -----------------------------------------------------------
    best = max(results, key=lambda x: x["acc"])

    plt.figure(figsize=(7, 4))
    plt.hist(best["model"].all_gates(), bins=60)
    plt.axvline(THRESHOLD, color="red", linestyle="--")
    plt.title("Gate Distribution")
    plt.tight_layout()
    plt.savefig("gate_distribution.png")
    plt.close()


# ===============================================================
# MAIN FUNCTION
# ===============================================================
def main():

    # Load data
    trainloader, testloader = get_data()

    results = []

    # Train for each lambda
    for lam in LAMBDAS:
        result = run_lambda(lam, trainloader, testloader)
        results.append(result)

    # Print final summary
    print("\n================ FINAL RESULTS ================")
    print("Lambda\tAccuracy\tSparsity")

    for r in results:
        print(
            f"{r['lambda']}\t"
            f"{r['acc']:.2f}%\t\t"
            f"{r['sparsity']:.2f}%"
        )

    # Save plots
    save_outputs(results)

    # Save best model
    best = max(results, key=lambda x: x["acc"])
    torch.save(best["model"].state_dict(), "best_model.pth")

    print("\nSaved Files:")
    print("tradeoff_plot.png")
    print("training_curves.png")
    print("gate_distribution.png")
    print("best_model.pth")


# ===============================================================
# RUN PROGRAM
# ===============================================================
if __name__ == "__main__":
    main()