import pandas as pd

# Load CSV
df = pd.read_csv("../dataset/dataset.csv")

print("Total images in dataset:", len(df))

# Create binary fracture label
df["fracture_label"] = df["fracture_visible"].fillna(0).astype(int)

print("Fracture distribution:")
print(df["fracture_label"].value_counts())

# Save new CSV
df.to_csv("../dataset/wrist_only.csv", index=False)

print("✅ wrist_only.csv created successfully (wrist-only dataset)")
