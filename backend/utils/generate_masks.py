import cv2
import os
import pandas as pd
import numpy as np

CSV_PATH = "../dataset/wrist_only.csv"
IMAGES_DIR = "../dataset/images_all"
MASK_DIR = "../dataset/masks_all"

os.makedirs(MASK_DIR, exist_ok=True)

df = pd.read_csv(CSV_PATH)

for _, row in df.iterrows():
    if row["fracture_label"] == 0:
        continue  # no fracture → empty mask

    img_name = row["filestem"] + ".png"
    img_path = os.path.join(IMAGES_DIR, img_name)

    img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        continue

    # Resize for consistency
    img = cv2.resize(img, (512, 512))

    # Edge detection
    edges = cv2.Canny(img, 50, 150)

    # Morphological dilation
    kernel = np.ones((3,3), np.uint8)
    dilated = cv2.dilate(edges, kernel, iterations=2)

    # Binary mask
    _, mask = cv2.threshold(dilated, 0, 255, cv2.THRESH_BINARY)

    cv2.imwrite(os.path.join(MASK_DIR, img_name), mask)

print("✅ Segmentation masks generated")
