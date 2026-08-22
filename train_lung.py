import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight

# ============================================================
# 1. DATASET PREPARATION
# ============================================================

base_path = "dataset/lung/IQOTH_NCCD"

classes = {
    "Bengin cases": "benign",
    "Malignant cases": "malignant",
    "Normal cases": "normal"
}

data = []

for folder_name, class_name in classes.items():

    folder_path = os.path.join(base_path, folder_name)

    for file_name in os.listdir(folder_path):

        if file_name.lower().endswith((".jpg", ".jpeg", ".png")):

            image_path = os.path.join(folder_path, file_name)

            data.append({
                "image_path": image_path,
                "class": class_name
            })

df = pd.DataFrame(data)

print("Total usable images:", len(df))

print("\nClass distribution:")
print(df["class"].value_counts())

# Label mapping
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

print("\nLung dataset preparation successful!")


# ============================================================
# 2. CLASS WEIGHTS
# ============================================================

classes_array = np.array([0, 1, 2])

class_weights_array = compute_class_weight(
    class_weight="balanced",
    classes=classes_array,
    y=train_df["label"]
)

class_weights = {
    int(class_id): float(weight)
    for class_id, weight in zip(classes_array, class_weights_array)
}

print("\nClass weights:")
print(class_weights)


# ============================================================
# 3. CREATE MOBILE NET V2 MODEL
# ============================================================

import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import GlobalAveragePooling2D, Dropout, Dense
from tensorflow.keras.models import Sequential

IMG_SIZE = 224
BATCH_SIZE = 16

base_model = MobileNetV2(
    weights="imagenet",
    include_top=False,
    input_shape=(IMG_SIZE, IMG_SIZE, 3)
)

# Initially freeze pretrained layers
base_model.trainable = False

model = Sequential([
    base_model,
    GlobalAveragePooling2D(),
    Dropout(0.4),
    Dense(3, activation="softmax")
])

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

print("\nImproved Lung MobileNetV2 model created successfully!")


# ============================================================
# 4. IMAGE DATA GENERATORS
# ============================================================

from tensorflow.keras.preprocessing.image import ImageDataGenerator

train_datagen = ImageDataGenerator(
    rescale=1.0 / 255,
    rotation_range=25,
    width_shift_range=0.15,
    height_shift_range=0.15,
    zoom_range=0.15,
    shear_range=0.10,
    horizontal_flip=True,
    fill_mode="nearest"
)

val_datagen = ImageDataGenerator(
    rescale=1.0 / 255
)

train_generator = train_datagen.flow_from_dataframe(
    train_df,
    x_col="image_path",
    y_col="label",
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode="raw",
    shuffle=True
)

val_generator = val_datagen.flow_from_dataframe(
    val_df,
    x_col="image_path",
    y_col="label",
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode="raw",
    shuffle=False
)

print("\nLung image data pipeline created successfully!")


# ============================================================
# 5. CALLBACKS
# ============================================================

from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

early_stopping = EarlyStopping(
    monitor="val_loss",
    patience=3,
    restore_best_weights=True,
    verbose=1
)

reduce_lr = ReduceLROnPlateau(
    monitor="val_loss",
    factor=0.3,
    patience=2,
    min_lr=0.00001,
    verbose=1
)


# ============================================================
# 6. INITIAL TRAINING
# ============================================================

print("\nStarting improved lung cancer model training...")

history = model.fit(
    train_generator,
    validation_data=val_generator,
    epochs=12,
    class_weight=class_weights,
    callbacks=[early_stopping, reduce_lr]
)

print("\nInitial training completed!")


# ============================================================
# 7. FINE-TUNING MOBILE NET V2
# ============================================================

print("\nStarting MobileNetV2 fine-tuning...")

# Unfreeze the base model
base_model.trainable = True

# Freeze most layers and train only the deeper layers
for layer in base_model.layers[:-30]:
    layer.trainable = False

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.00001),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

fine_tune_history = model.fit(
    train_generator,
    validation_data=val_generator,
    epochs=8,
    class_weight=class_weights,
    callbacks=[early_stopping, reduce_lr]
)

print("\nFine-tuning completed!")


# ============================================================
# 8. SAVE IMPROVED MODEL
# ============================================================

model.save("models/lung_cancer_model_improved.keras")

print("\nImproved lung cancer model saved successfully!")
print("Saved as: models/lung_cancer_model_improved.keras")