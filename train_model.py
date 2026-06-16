import torch
import torch.nn as nn
from torchvision import models, datasets, transforms
from torch.utils.data import DataLoader

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# -----------------------------
# TRANSFORMS (REDUCED AUGMENTATION for better generalization)
# -----------------------------
train_transform = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.RandomHorizontalFlip(p=0.5),  # Only mild flip
    transforms.ColorJitter(brightness=0.05, contrast=0.05),  # Very mild color change
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

val_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

# -----------------------------
# DATASETS
# -----------------------------
train_path = "data/train"
val_path = "data/val"

train_data = datasets.ImageFolder(train_path, transform=train_transform)
val_data = datasets.ImageFolder(val_path, transform=val_transform)

print("Classes (index -> name):")
for idx, cls_name in enumerate(train_data.classes):
    print(f"{idx}: {cls_name}")

print(f"Train samples: {len(train_data)}, Val samples: {len(val_data)}")

train_loader = DataLoader(train_data, batch_size=16, shuffle=True)  # Larger batch
val_loader = DataLoader(val_data, batch_size=16, shuffle=False)

# -----------------------------
# MODEL (UNFREEZE layer3 + layer4 + FC)
# -----------------------------
model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)

# Unfreeze MORE layers for better generalization
for name, param in model.named_parameters():
    if ("layer3" in name) or ("layer4" in name) or ("fc" in name):
        param.requires_grad = True
    else:
        param.requires_grad = False

model.fc = nn.Linear(model.fc.in_features, 2)
model = model.to(device)

# Show trainable parameters
trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
total_params = sum(p.numel() for p in model.parameters())
print(f"Trainable params: {trainable_params:,} / {total_params:,} ({100*trainable_params/total_params:.1f}%)")

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(
    filter(lambda p: p.requires_grad, model.parameters()),
    lr=0.00005,  # Slightly lower LR
    weight_decay=1e-4  # Add regularization
)

# -----------------------------
# TRAINING (More epochs)
# -----------------------------
EPOCHS = 25  # More epochs

best_val_acc = 0.0
for epoch in range(EPOCHS):
    model.train()
    train_loss = 0.0
    train_correct = 0

    for img, lbl in train_loader:
        img, lbl = img.to(device), lbl.to(device)
        optimizer.zero_grad()
        out = model(img)
        loss = criterion(out, lbl)
        loss.backward()
        optimizer.step()

        train_loss += loss.item()
        train_correct += (out.argmax(1) == lbl).sum().item()

    train_acc = 100.0 * train_correct / len(train_data)

    # ------ Validation ------
    model.eval()
    val_correct = 0
    with torch.no_grad():
        for img, lbl in val_loader:
            img, lbl = img.to(device), lbl.to(device)
            out = model(img)
            val_correct += (out.argmax(1) == lbl).sum().item()

    val_acc = 100.0 * val_correct / len(val_data)
    
    # Save best model
    if val_acc > best_val_acc:
        best_val_acc = val_acc
        torch.save(model.state_dict(), "deepfake_model.pth")
        print(f"  → NEW BEST MODEL SAVED! Val Acc: {val_acc:.2f}%")
    
    
    print(f"Epoch {epoch+1}/{EPOCHS} | Train: {train_acc:.2f}% | Val: {val_acc:.2f}% | Best: {best_val_acc:.2f}%")

print(f"\nTraining complete! Best validation accuracy: {best_val_acc:.2f}%")
print("Best model saved as deepfake_model.pth")
