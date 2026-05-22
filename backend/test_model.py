import torch
import pandas as pd
from utils.dataset import FractureDataset
from models.unet_resnet50 import UNetResNet50

df = pd.read_csv("../dataset/wrist_only.csv").head(2)

dataset = FractureDataset(
    "../dataset/images/train",
    "../dataset/masks/train",
    df
)

img, mask, label, depth = dataset[0]

model = UNetResNet50()
seg, cls, d = model(img.unsqueeze(0))

print(seg.shape)   # [1, 1, H, W]
print(cls.shape)   # [1, 2]
print(d.shape)     # [1]
