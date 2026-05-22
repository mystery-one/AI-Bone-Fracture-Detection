import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd
import os
from torch.utils.data import DataLoader

from models.unet_resnet50 import UNetResNet50
from utils.dataset import FractureDataset
from utils.metrics import dice_score, iou_score

def filter_df_by_folder(df, folder_path):
    files = set([f.replace(".png", "") for f in os.listdir(folder_path)])
    return df[df["filestem"].isin(files)]

# Device
device = "cuda" if torch.cuda.is_available() else "cpu"
print("Using device:", device)

# Load CSV
df = pd.read_csv("../dataset/wrist_only.csv")

# Split CSV according to folders
train_df = filter_df_by_folder(df, "../dataset/images/train")
val_df   = filter_df_by_folder(df, "../dataset/images/val")
test_df  = filter_df_by_folder(df, "../dataset/images/test")

print("Train samples:", len(train_df))
print("Val samples:", len(val_df))
print("Test samples:", len(test_df))


# Datasets
train_ds = FractureDataset("../dataset/images/train", "../dataset/masks/train", train_df)
val_ds   = FractureDataset("../dataset/images/val", "../dataset/masks/val", val_df)

train_loader = DataLoader(train_ds, batch_size=4, shuffle=True)
val_loader   = DataLoader(val_ds, batch_size=4, shuffle=False)

# Model
model = UNetResNet50().to(device)

# Losses
bce_loss = nn.BCEWithLogitsLoss()
ce_loss  = nn.CrossEntropyLoss()
mse_loss = nn.MSELoss()

# Optimizer
optimizer = optim.Adam(model.parameters(), lr=1e-4)

# Training
epochs = 10

for epoch in range(epochs):
    model.train()
    train_dice = 0

    for imgs, masks, labels, depths in train_loader:
        imgs, masks = imgs.to(device), masks.to(device)
        labels, depths = labels.to(device), depths.to(device)

        optimizer.zero_grad()

        seg_pred, cls_pred, depth_pred = model(imgs)

        # Resize mask to match seg output
        masks = nn.functional.interpolate(
            masks, size=seg_pred.shape[-2:], mode="nearest"
        )

        loss_seg = bce_loss(seg_pred, masks)
        loss_cls = ce_loss(cls_pred, labels)
        loss_dep = mse_loss(depth_pred, depths)

        loss = loss_seg + loss_cls + 0.1 * loss_dep
        loss.backward()
        optimizer.step()

        train_dice += dice_score(seg_pred, masks).item()

    # Validation
    model.eval()
    val_dice = 0

    with torch.no_grad():
        for imgs, masks, labels, depths in val_loader:
            imgs, masks = imgs.to(device), masks.to(device)
            labels = labels.to(device)

            seg_pred, cls_pred, _ = model(imgs)
            masks = nn.functional.interpolate(
                masks, size=seg_pred.shape[-2:], mode="nearest"
            )

            val_dice += dice_score(seg_pred, masks).item()

    print(
        f"Epoch [{epoch+1}/{epochs}] | "
        f"Train Dice: {train_dice/len(train_loader):.4f} | "
        f"Val Dice: {val_dice/len(val_loader):.4f}"
    )

# Save model
torch.save(model.state_dict(), "models/fracture_model.pth")
print("✅ Model saved as fracture_model.pth")
