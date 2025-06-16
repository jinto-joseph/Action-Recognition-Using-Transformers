import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from dataloader import VideoDataset
from model import TransformerActionModel
import wandb

wandb.init(project="24KIDS416", name="transformer-baseline")

transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.ToTensor()
])

train_dataset = VideoDataset("24KIDS416/train", transform=transform)
val_dataset = VideoDataset("24KIDS416/val", transform=transform)

train_loader = DataLoader(train_dataset, batch_size=2, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=2)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = TransformerActionModel(num_classes=10).to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
criterion = nn.CrossEntropyLoss()

# Training loop
for epoch in range(3):  # Keep small for testing
    model.train()
    total_loss = 0
    for frames, labels in train_loader:
        frames, labels = frames.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(frames)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        wandb.log({"loss": loss.item()})
        total_loss += loss.item()
    
    print(f"Epoch {epoch+1}, Loss: {total_loss / len(train_loader)}")
