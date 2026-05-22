import torch
import pandas as pd
import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, confusion_matrix
from torch.utils.data import DataLoader

from models.unet_resnet50 import UNetResNet50
from utils.dataset import FractureDataset
from utils.metrics import dice_score, iou_score

device = "cuda" if torch.cuda.is_available() else "cpu"

# Load CSV
df = pd.read_csv("../dataset/wrist_only.csv")

# Filter test set only
def filter_df_by_folder(df, folder):
    import os
    files = set([f.replace(".png", "") for f in os.listdir(folder)])
    return df[df["filestem"].isin(files)]

test_df = filter_df_by_folder(df, "../dataset/images/test")

test_ds = FractureDataset(
    "../dataset/images/test",
    "../dataset/masks/test",
    test_df
)

test_loader = DataLoader(test_ds, batch_size=4, shuffle=False)

# Load model
model = UNetResNet50().to(device)
model.load_state_dict(torch.load("models/fracture_model.pth"))
model.eval()

all_preds = []
all_labels = []
dice_scores = []
iou_scores = []

with torch.no_grad():
    for imgs, masks, labels, depths in test_loader:
        imgs, masks = imgs.to(device), masks.to(device)
        labels = labels.to(device)

        seg_pred, cls_pred, _ = model(imgs)

        preds = torch.argmax(cls_pred, dim=1)

        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

        masks = torch.nn.functional.interpolate(
            masks, size=seg_pred.shape[-2:], mode="nearest"
        )

        dice_scores.append(dice_score(seg_pred, masks).item())
        iou_scores.append(iou_score(seg_pred, masks).item())

# Metrics
acc = accuracy_score(all_labels, all_preds)
prec = precision_score(all_labels, all_preds)
rec = recall_score(all_labels, all_preds)
cm = confusion_matrix(all_labels, all_preds)

print("Accuracy:", acc)
print("Precision:", prec)
print("Recall:", rec)
print("Mean Dice:", np.mean(dice_scores))
print("Mean IoU:", np.mean(iou_scores))
print("Confusion Matrix:\n", cm)
