import os
import pandas as pd
from sklearn.model_selection import train_test_split

# Dataset path
base_path = "dataset/breast/BUSI"

# Breast cancer classes
classes = ["benign", "malignant", "normal"]

# Store image paths and labels
data = []

for class_name in classes:

    folder_path = os.path.join(base_path, class_name)

    for file_name in os.listdir(folder_path):

        # Use only actual ultrasound images
        if (
            file_name.lower().endswith((".png", ".jpg", ".jpeg"))
            and "mask" not in file_name.lower()
        ):

            image_path = os.path.join(folder_path, file_name)

            data.append({
                "image_path": image_path,
                "class": class_name
            })

# Create DataFrame
df = pd.DataFrame(data)

print("Total usable images:", len(df))

print("\nClass distribution:")
print(df["class"].value_counts())

# Convert class names to numbers
label_map = {
    "benign": 0,
    "malignant": 1,
    "normal": 2
}

df["label"] = df["class"].map(label_map)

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

print("\nBreast dataset preparation successful!")

import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import GlobalAveragePooling2D, Dropout, Dense
from tensorflow.keras.models import Sequential

# Image and training settings
IMG_SIZE = 224
BATCH_SIZE = 16

# Load pretrained MobileNetV2
base_model = MobileNetV2(
    weights="imagenet",
    include_top=False,
    input_shape=(IMG_SIZE, IMG_SIZE, 3)
)

# Freeze pretrained layers
base_model.trainable = False

# Create breast cancer model
model = Sequential([
    base_model,
    GlobalAveragePooling2D(),
    Dropout(0.3),
    Dense(3, activation="softmax")
])

# Compile model
model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

# Display model
model.summary()

print("Breast MobileNetV2 model created successfully!")

from tensorflow.keras.preprocessing.image import ImageDataGenerator

# Image preprocessing
datagen = ImageDataGenerator(
    rescale=1./255
)

# Training data generator
train_generator = datagen.flow_from_dataframe(
    train_df,
    x_col="image_path",
    y_col="label",
    target_size=(224, 224),
    batch_size=16,
    class_mode="raw",
    shuffle=True
)

# Validation data generator
val_generator = datagen.flow_from_dataframe(
    val_df,
    x_col="image_path",
    y_col="label",
    target_size=(224, 224),
    batch_size=16,
    class_mode="raw",
    shuffle=False
)

print("Breast image data pipeline created successfully!")

print("\nStarting breast cancer model training...")

history = model.fit(
    train_generator,
    validation_data=val_generator,
    epochs=5
)

print("\nBreast cancer model training completed!")

# Save the trained breast cancer model
model.save("models/breast_cancer_model.keras")

print("Breast cancer model saved successfully!")