from pathlib import Path
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

DATA_ROOT = Path("part2_data/acne04_patches")

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])

train_ds = datasets.ImageFolder(DATA_ROOT / "train", transform=transform)
val_ds = datasets.ImageFolder(DATA_ROOT / "val", transform=transform)
test_ds = datasets.ImageFolder(DATA_ROOT / "test", transform=transform)

train_loader = DataLoader(train_ds, batch_size=32, shuffle=True)
val_loader = DataLoader(val_ds, batch_size=32, shuffle=False)
test_loader = DataLoader(test_ds, batch_size=32, shuffle=False)

print("classes:", train_ds.classes)
print("train:", len(train_ds))
print("val:", len(val_ds))
print("test:", len(test_ds))

images, labels = next(iter(train_loader))
print("batch images shape:", images.shape)
print("batch labels shape:", labels.shape)