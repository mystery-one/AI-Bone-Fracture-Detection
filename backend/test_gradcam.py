import torch
import cv2
import numpy as np
import pandas as pd

from models.unet_resnet50 import UNetResNet50
from utils.gradcam import GradCAM
from utils.dataset import FractureDataset

device = "cuda" if torch.cuda.is_available() else "cpu"

# Load model
model = UNetResNet50().to(device)
model.load_state_dict(torch.load("models/fracture_model.pth"))
model.eval()

# Load one fracture sample
import os
import pandas as pd

df = pd.read_csv("../dataset/wrist_only.csv")

test_images = os.listdir("../dataset/images/test")

# Remove .png extension
test_images = [f.replace(".png", "") for f in test_images]

# Filter CSV to only test images
test_df = df[df["filestem"].isin(test_images)]

# Pick a fracture case from test set
sample = test_df[test_df["fracture_label"] == 1].iloc[0]

dataset = FractureDataset(
    "../dataset/images/test",
    "../dataset/masks/test",
    df[df["filestem"] == sample["filestem"]]
)

img, mask, label, depth = dataset[0]
img = img.unsqueeze(0).to(device)

# Grad-CAM
gradcam = GradCAM(model)
cam = gradcam.generate(img, class_idx=1)

# Load original image
import os

img_path = os.path.join("..", "dataset", "images", "test", sample["filestem"] + ".png")
orig = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)

orig = cv2.resize(orig, (512, 512))
orig = cv2.cvtColor(orig, cv2.COLOR_GRAY2BGR)

if orig is None:
    raise FileNotFoundError(f"Could not read image: {img_path}")

heatmap = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
overlay = cv2.addWeighted(orig, 0.6, heatmap, 0.4, 0)

cv2.imwrite("gradcam_output.png", overlay)
print("✅ Grad-CAM saved as gradcam_output.png")
