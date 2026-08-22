import os

base_path = "dataset/lung/IQOTH_NCCD"

classes = {
    "Benign": "Bengin cases",
    "Malignant": "Malignant cases",
    "Normal": "Normal cases"
}

print("Lung Cancer Dataset Check")
print("----------------------------")

total = 0

for name, folder in classes.items():
    folder_path = os.path.join(base_path, folder)

    files = [
        f for f in os.listdir(folder_path)
        if f.lower().endswith((".jpg", ".jpeg", ".png"))
    ]

    print(f"{name} images:", len(files))
    total += len(files)

print("----------------------------")
print("Total usable images:", total)

if total > 0:
    print("Dataset check successful!")
else:
    print("No images found. Check the folder structure.")