import os
import shutil

parts = [
    "../dataset/images_part1",
    "../dataset/images_part2",
    "../dataset/images_part3",
    "../dataset/images_part4",
]

output = "../dataset/images_all"
os.makedirs(output, exist_ok=True)

for part in parts:
    for img in os.listdir(part):
        shutil.copy(
            os.path.join(part, img),
            os.path.join(output, img)
        )

print("✅ All images merged into dataset/images_all")
