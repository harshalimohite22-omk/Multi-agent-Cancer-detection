import os
import pandas as pd
from sklearn.model_selection import train_test_split

# Dataset paths
metadata_path = "dataset/skin/HAM10000/HAM10000_metadata.csv"

image_folder_1 = "dataset/skin/HAM10000/HAM10000_images_part_1"
image_folder_2 = "dataset/skin/HAM10000/HAM10000_images_part_2"

# Load metadata
df = pd.read_csv(metadata_path)

# Create image path
def find_image(image_id):
    path1 = os.path.join(image_folder_1, image_id + ".jpg")
    path2 = os.path.join(image_folder_2, image_id + ".jpg")

    if os.path.exists(path1):
        return path1
    elif os.path.exists(path2):
        return path2
    return None

df["image_path"] = df["image_id"].apply(find_image)

# Remove missing images
df = df.dropna(subset=["image_path"])

print("Total usable images:", len(df))

# Convert diagnosis labels to numbers
labels = sorted(df["dx"].unique())

label_map = {label: index for index, label in enumerate(labels)}

df["label"] = df["dx"].map(label_map)

print("\nLabel mapping:")
print(label_map)

# Split dataset
train_df, val_df = train_test_split(
    df,
    test_size=0.2,
    random_state=42,
    stratify=df["label"]
)

print("\nTraining images:", len(train_df))
print("Validation images:", len(val_df))

print("\nDataset preparation successful!")

import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import MobileNetV2

# Image settings
IMG_SIZE = 224
BATCH_SIZE = 32
NUM_CLASSES = len(labels)

# Load pretrained MobileNetV2
base_model = MobileNetV2(
    weights="imagenet",
    include_top=False,
    input_shape=(IMG_SIZE, IMG_SIZE, 3)
)

# Freeze pretrained layers
base_model.trainable = False

# Add our own classification layers
model = models.Sequential([
    base_model,
    layers.GlobalAveragePooling2D(),
    layers.Dropout(0.2),
    layers.Dense(NUM_CLASSES, activation="softmax")
])

# Compile model
model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

# Display model information
model.summary()

from tensorflow.keras.preprocessing.image import ImageDataGenerator

# Image preprocessing
datagen = ImageDataGenerator(
    rescale=1.0 / 255
)

# Create training data generator
train_generator = datagen.flow_from_dataframe(
    train_df,
    x_col="image_path",
    y_col="label",
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode="raw",
    shuffle=True
)

# Create validation data generator
val_generator = datagen.flow_from_dataframe(
    val_df,
    x_col="image_path",
    y_col="label",
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode="raw",
    shuffle=False
)

print("Image data pipeline created successfully!")

# Train the model
print("\nStarting model training...")

history = model.fit(
    train_generator,
    validation_data=val_generator,
    epochs=5
)

print("\nModel training completed!")

# Save the trained model
model.save("models/skin_cancer_model.keras")

print("Model saved successfully!")