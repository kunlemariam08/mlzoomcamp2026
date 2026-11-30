import json
import random

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

# Reproducibility settings: before datasets, loaders, model, and optimizer.
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.use_deterministic_algorithms(True)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
device = torch.device("cpu")

MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]

baseline_transform = transforms.Compose([
    transforms.Resize((200, 200), interpolation=transforms.InterpolationMode.BILINEAR),
    transforms.ToTensor(),
    transforms.Normalize(mean=MEAN, std=STD),
])

evaluation_transform = transforms.Compose([
    transforms.Resize((200, 200), interpolation=transforms.InterpolationMode.BILINEAR),
    transforms.ToTensor(),
    transforms.Normalize(mean=MEAN, std=STD),
])

augmented_transform = transforms.Compose([
    transforms.Resize((200, 200), interpolation=transforms.InterpolationMode.BILINEAR),
    transforms.RandomRotation(50, interpolation=transforms.InterpolationMode.NEAREST),
    transforms.RandomResizedCrop(
        200,
        scale=(0.9, 1.0),
        ratio=(0.9, 1.1),
        interpolation=transforms.InterpolationMode.BILINEAR,
    ),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize(mean=MEAN, std=STD),
])

train_dataset = datasets.ImageFolder("data/train", transform=baseline_transform)
evaluation_dataset = datasets.ImageFolder("data/test", transform=evaluation_transform)

print("Class mapping:", train_dataset.class_to_idx)
print("Training images:", len(train_dataset))
print("Evaluation images:", len(evaluation_dataset))

if train_dataset.class_to_idx != {"curly": 0, "straight": 1}:
    raise ValueError(f"Unexpected class mapping: {train_dataset.class_to_idx}")
if evaluation_dataset.class_to_idx != train_dataset.class_to_idx:
    raise ValueError("Training and evaluation class mappings differ.")
if len(train_dataset) != 800 or len(evaluation_dataset) != 201:
    raise ValueError(
        f"Expected 800 training and 201 evaluation images; got "
        f"{len(train_dataset)} and {len(evaluation_dataset)}."
    )

loader_generator = torch.Generator().manual_seed(SEED)
train_loader = DataLoader(
    train_dataset,
    batch_size=20,
    shuffle=True,
    num_workers=0,
    generator=loader_generator,
)
evaluation_loader = DataLoader(
    evaluation_dataset,
    batch_size=20,
    shuffle=False,
    num_workers=0,
)


class HairModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, 32, kernel_size=3, stride=1, padding=0)
        self.pool = nn.MaxPool2d(kernel_size=2)
        self.hidden = nn.Linear(32 * 99 * 99, 64)
        self.output = nn.Linear(64, 1)

    def forward(self, x):
        x = self.pool(F.relu(self.conv(x)))
        x = x.flatten(start_dim=1)
        x = F.relu(self.hidden(x))
        return self.output(x)


# One model and optimizer for both consecutive phases.
model = HairModel().to(device)
criterion = nn.BCEWithLogitsLoss()
optimizer = torch.optim.SGD(model.parameters(), lr=0.002, momentum=0.8)
parameter_count = sum(p.numel() for p in model.parameters())
print("Trainable parameters:", parameter_count)


def train_one_epoch():
    model.train()
    total_loss = 0.0
    total_correct = 0
    total_examples = 0

    for images, labels in train_loader:
        images = images.to(device)
        labels = labels.float().to(device).view(-1, 1)

        optimizer.zero_grad()
        logits = model(images)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        predictions = torch.sigmoid(logits) >= 0.5
        total_loss += loss.item() * images.size(0)
        total_correct += (predictions == labels.bool()).sum().item()
        total_examples += images.size(0)

    return total_loss / total_examples, total_correct / total_examples


def evaluate():
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_examples = 0

    with torch.no_grad():
        for images, labels in evaluation_loader:
            images = images.to(device)
            labels = labels.float().to(device).view(-1, 1)

            logits = model(images)
            loss = criterion(logits, labels)
            predictions = torch.sigmoid(logits) >= 0.5

            total_loss += loss.item() * images.size(0)
            total_correct += (predictions == labels.bool()).sum().item()
            total_examples += images.size(0)

    return total_loss / total_examples, total_correct / total_examples


def run_phase(phase_name, epochs):
    history = {
        "train_loss": [],
        "train_accuracy": [],
        "evaluation_loss": [],
        "evaluation_accuracy": [],
    }

    for epoch in range(epochs):
        train_loss, train_accuracy = train_one_epoch()
        evaluation_loss, evaluation_accuracy = evaluate()

        history["train_loss"].append(train_loss)
        history["train_accuracy"].append(train_accuracy)
        history["evaluation_loss"].append(evaluation_loss)
        history["evaluation_accuracy"].append(evaluation_accuracy)

        print(
            f"{phase_name} epoch {epoch + 1}/{epochs} | "
            f"train_loss={train_loss:.6f} | "
            f"train_accuracy={train_accuracy:.4f} | "
            f"evaluation_loss={evaluation_loss:.6f} | "
            f"evaluation_accuracy={evaluation_accuracy:.4f}",
            flush=True,
        )

    return history


# Baseline phase: 10 epochs.
baseline_history = run_phase("Baseline", 10)
with open("history_baseline.json", "w", encoding="utf-8") as f:
    json.dump(baseline_history, f, indent=2)

# Change only the training transform. Keep the same model, optimizer,
# training loader, evaluation dataset, and evaluation loader.
train_dataset.transform = augmented_transform

# Augmented phase: 10 additional epochs; save only these ten epochs.
augmented_history = run_phase("Augmented", 10)
with open("history_augmented.json", "w", encoding="utf-8") as f:
    json.dump(augmented_history, f, indent=2)

q3 = float(np.median(baseline_history["train_accuracy"]))
q4 = float(np.std(baseline_history["train_loss"], ddof=0))
q5 = float(np.mean(augmented_history["evaluation_loss"]))
q6 = float(np.mean(augmented_history["evaluation_accuracy"][-5:]))

print("\nFINAL HOMEWORK ANSWERS")
print("Q1: nn.BCEWithLogitsLoss()")
print(f"Q2: {parameter_count}")
print(f"Q3: {q3:.2f}")
print(f"Q4: {q4:.3f}")
print(f"Q5: {q5:.3f}")
print(f"Q6: {q6:.2f}")
print("\nCreated history_baseline.json and history_augmented.json")
