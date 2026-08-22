import os
import pandas as pd

metadata_path = "dataset/skin/HAM10000/HAM10000_metadata.csv"

df = pd.read_csv(metadata_path)

image_folder_1 = "dataset/skin/HAM10000/HAM10000_images_part_1"
image_folder_2 = "dataset/skin/HAM10000/HAM10000_images_part_2"

images_1 = os.listdir(image_folder_1)
images_2 = os.listdir(image_folder_2)

all_images = images_1 + images_2

print("Metadata records:", len(df))
print("Images found:", len(all_images))

print("\nFirst 5 image files:")
print(all_images[:5])

print("\nImage connection test successful!")