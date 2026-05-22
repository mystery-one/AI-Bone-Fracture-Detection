import os
import cv2
import torch
from torch.utils.data import Dataset
import numpy as np

class FractureDataset(Dataset):
    def __init__(self, img_dir, mask_dir, csv_df):
        self.img_dir = img_dir
        self.mask_dir = mask_dir
        self.df = csv_df.reset_index(drop=True)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        fname = row["filestem"] + ".png"

        # Image
        img = cv2.imread(os.path.join(self.img_dir, fname), cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise FileNotFoundError(f"Image not found: {fname}")
        img = cv2.resize(img, (512, 512))

        img = img / 255.0
        img = torch.tensor(img, dtype=torch.float32)
        img = img.unsqueeze(0)
        img = img.repeat(3, 1, 1)


        # Mask
        mask = cv2.imread(os.path.join(self.mask_dir, fname), cv2.IMREAD_GRAYSCALE)
        mask = cv2.resize(mask, (512, 512))
        mask = (mask > 0).astype(np.float32)
        mask = torch.tensor(mask).unsqueeze(0)

        # Classification label
        label = torch.tensor(row["fracture_label"], dtype=torch.long)

        # Depth estimation (mm)
        pixel_spacing = float(str(row["pixel_spacing"]).split()[0])
        fracture_pixels = mask.sum().item()
        depth_mm = fracture_pixels * pixel_spacing * 0.01  # scaled, stable
        depth_mm = torch.tensor(depth_mm, dtype=torch.float32)

        return img, mask, label, depth_mm
