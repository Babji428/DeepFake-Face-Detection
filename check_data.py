from torchvision.datasets import ImageFolder

train_data = ImageFolder("data/train")
val_data = ImageFolder("data/val")

print("Classes:", train_data.classes)
print("Train samples:", len(train_data))
print("Val samples:", len(val_data))
