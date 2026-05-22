import os
import shutil
import pandas as pd
from sklearn.model_selection import train_test_split

CSV_PATH = "../dataset/wrist_only.csv"
IMG_SRC = "../dataset/images_all"
MASK_SRC = "../dataset/masks_all"

IMG_DST = "../dataset/images"
MASK_DST = "../dataset/masks"

for split in ["train", "val", "test"]:
    os.makedirs(os.path.join(IMG_DST, split), exist_ok=True)
    os.makedirs(os.path.join(MASK_DST, split), exist_ok=True)

df = pd.read_csv(CSV_PATH)

# Stratified split (important for imbalance)
train_df, temp_df = train_test_split(
    df, test_size=0.3, stratify=df["fracture_label"], random_state=42
)

val_df, test_df = train_test_split(
    temp_df, test_size=0.5, stratify=temp_df["fracture_label"], random_state=42
)

def copy_files(subset_df, split):
    for _, row in subset_df.iterrows():
        fname = row["filestem"] + ".png"

        shutil.copy(
            os.path.join(IMG_SRC, fname),
            os.path.join(IMG_DST, split, fname)
        )

        mask_path = os.path.join(MASK_SRC, fname)
        if os.path.exists(mask_path):
            shutil.copy(
                mask_path,
                os.path.join(MASK_DST, split, fname)
            )
        else:
            # create empty mask for normal images
            import numpy as np, cv2
            empty = np.zeros((512,512), dtype="uint8")
            cv2.imwrite(os.path.join(MASK_DST, split, fname), empty)

copy_files(train_df, "train")
copy_files(val_df, "val")
copy_files(test_df, "test")

print("✅ Train / Val / Test split completed")
