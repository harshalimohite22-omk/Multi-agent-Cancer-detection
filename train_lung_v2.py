import os
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight

import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import GlobalAveragePooling2D, Dropout, Dense, BatchNormalization
from tensorflow.keras.models import Sequential
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint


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


# ============================================================
# 2. LABEL MAPPING
# ============================================================

label_map = {
    "benign": 0,
    "malignant": 1,
    "normal": 2
}

df["label"] = df["class"].map(label_map)

print("\nLabel mapping:")
print(label_map)


# ============================================================
# 3. TRAIN / VALIDATION SPLIT
# ============================================================

train_df, val_df = train_test_split(
    df,
    test_size=0.2,
    random_state=42,
    stratify=df["label"]
)

print("\nTraining images:", len(train_df))
print("Validation images:", len(val_df))

print("\nLung V2 dataset preparation successful!")


# ============================================================
# 4. CLASS WEIGHTS
# ============================================================

classes_array = np.array([0, 1, 2])

weights = compute_class_weight(
    class_weight="balanced",
    classes=classes_array,
    y=train_df["label"]
)

class_weights = dict(zip(classes_array, weights))

print("\nClass weights:")
print(class_weights)


# ============================================================
# 5. IMAGE SETTINGS
# ============================================================

IMG_SIZE = 224
BATCH_SIZE = 16


# ============================================================
# 6. DATA AUGMENTATION
# ============================================================

train_datagen = ImageDataGenerator(
    rescale=1.0 / 255,

    rotation_range=15,
    width_shift_range=0.08,
    height_shift_range=0.08,

    zoom_range=0.15,

    horizontal_flip=True,

    fill_mode="nearest"
)

val_datagen = ImageDataGenerator(
    rescale=1.0 / 255
)


# ============================================================
# 7. TRAINING GENERATOR
# ============================================================

train_generator = train_datagen.flow_from_dataframe(
    train_df,
    x_col="image_path",
    y_col="label",

    target_size=(IMG_SIZE, IMG_SIZE),

    batch_size=BATCH_SIZE,

    class_mode="raw",

    shuffle=True,

    seed=42
)


# ============================================================
# 8. VALIDATION GENERATOR
# ============================================================

val_generator = val_datagen.flow_from_dataframe(
    val_df,
    x_col="image_path",
    y_col="label",

    target_size=(IMG_SIZE, IMG_SIZE),

    batch_size=BATCH_SIZE,

    class_mode="raw",

    shuffle=False
)


print("\nLung V2 image data pipeline created successfully!")


# ============================================================
# 9. MOBILE NET V2
# ============================================================

base_model = MobileNetV2(
    weights="imagenet",
    include_top=False,

    input_shape=(IMG_SIZE, IMG_SIZE, 3)
)

# Freeze pretrained layers initially
base_model.trainable = False


# ============================================================
# 10. CREATE V2 MODEL
# ============================================================

model = Sequential([

    base_model,

    GlobalAveragePooling2D(),

    BatchNormalization(),

    Dropout(0.4),

    Dense(
        128,
        activation="relu"
    ),

    Dropout(0.3),

    Dense(
        3,
        activation="softmax"
    )
])


# ============================================================
# 11. COMPILE MODEL
# ============================================================

model.compile(

    optimizer=tf.keras.optimizers.Adam(
        learning_rate=0.001
    ),

    loss="sparse_categorical_crossentropy",

    metrics=["accuracy"]
)


print("\nLung V2 MobileNetV2 model created successfully!")

model.summary()


# ============================================================
# 12. CALLBACKS
# ============================================================

checkpoint = ModelCheckpoint(
    "models/lung_cancer_model_v2_best.keras",

    monitor="val_accuracy",

    save_best_only=True,

    mode="max",

    verbose=1
)

early_stopping = EarlyStopping(
    monitor="val_accuracy",

    patience=4,

    restore_best_weights=True,

    mode="max",

    verbose=1
)

reduce_lr = ReduceLROnPlateau(
    monitor="val_loss",

    factor=0.3,

    patience=2,

    min_lr=1e-6,

    verbose=1
)


# ============================================================
# 13. INITIAL TRAINING
# ============================================================

print("\nStarting Lung V2 initial training...")

history = model.fit(

    train_generator,

    validation_data=val_generator,

    epochs=12,

    class_weight=class_weights,

    callbacks=[
        checkpoint,
        early_stopping,
        reduce_lr
    ]
)


print("\nInitial Lung V2 training completed!")


# ============================================================
# 14. FINE-TUNING
# ============================================================

print("\nStarting Lung V2 fine-tuning...")


# Unfreeze MobileNetV2
base_model.trainable = True


# Freeze the earlier layers
for layer in base_model.layers[:-30]:

    layer.trainable = False


# Recompile with very small learning rate
model.compile(

    optimizer=tf.keras.optimizers.Adam(
        learning_rate=1e-5
    ),

    loss="sparse_categorical_crossentropy",

    metrics=["accuracy"]
)


fine_tune_history = model.fit(

    train_generator,

    validation_data=val_generator,

    epochs=8,

    class_weight=class_weights,

    callbacks=[
        checkpoint,
        early_stopping,
        reduce_lr
    ]
)


print("\nLung V2 fine-tuning completed!")


# ============================================================
# 15. SAVE FINAL MODEL
# ============================================================

model.save(
    "models/lung_cancer_model_v2.keras"
)

print("\n==============================================")
print("Lung Cancer V2 model saved successfully!")
print("==============================================")

print(
    "Best model: models/lung_cancer_model_v2_best.keras"
)

print(
    "Final model: models/lung_cancer_model_v2.keras"
)