import torch
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader
import torch.nn as nn
import torch.optim as optim
import pickle
import os

# =========================
# PATH DATASET
# =========================
DATASET_PATH = "C:/Users/USER/OneDrive/Dokumen/deeep learning/fruits-360-original-size/fruits-360-original-size/Training"

if not os.path.exists(DATASET_PATH):
    print("❌ Dataset tidak ditemukan!")
    exit()

# =========================
# TRANSFORM (REAL IMAGE READY)
# =========================
transform = transforms.Compose([
    transforms.Resize((100, 100)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(20),
    transforms.ColorJitter(brightness=0.2, contrast=0.2),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

# =========================
# LOAD DATASET
# =========================
train_dataset = datasets.ImageFolder(DATASET_PATH, transform=transform)
train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)

class_names = train_dataset.classes

with open("class_names.pkl", "wb") as f:
    pickle.dump(class_names, f)

print("📌 Total kelas:", len(class_names))

# =========================
# MODEL (RESNET)
# =========================
model = models.resnet18(pretrained=True)

# Freeze layer awal (biar stabil)
for param in model.parameters():
    param.requires_grad = False

model.fc = nn.Linear(model.fc.in_features, len(class_names))

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = model.to(device)

# =========================
# TRAINING
# =========================
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.fc.parameters(), lr=0.001)

EPOCHS = 10

print("🚀 Training mulai...")

for epoch in range(EPOCHS):
    model.train()
    total_loss = 0

    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    print(f"✅ Epoch {epoch+1}/{EPOCHS} - Loss: {total_loss:.4f}")

torch.save(model.state_dict(), "model.pth")

print("🎉 Training selesai!")