import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight

import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import (
    GlobalAveragePooling2D,
    Dropout,
    Dense,
    BatchNormalization
)
from tensorflow.keras.models import Sequential
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import (
    EarlyStopping,
    ReduceLROnPlateau,
    ModelCheckpoint
)

# ============================================================
# 1. SETTINGS & PATHS
# ============================================================

IMG_SIZE = 224
BATCH_SIZE = 16
SEED = 42

BASE_DATASET_PATH = "dataset/blood/C-NMC_Leukemia/training_data"

MODEL_BEST_PATH = "models/blood_cancer_model_v2_best.keras"
MODEL_FINAL_PATH = "models/blood_cancer_model_v2.keras"

os.makedirs("models", exist_ok=True)


# ============================================================
# 2. DATASET PREPARATION
# ============================================================

print("\n==========================================")
print("BLOOD CANCER V2 DATASET PREPARATION")
print("==========================================")

data = []
folds = ["fold_0", "fold_1", "fold_2"]

# Mapping fold subdirectories to standardized class labels
# 'hem' -> Normal blood cells
# 'all' -> Acute Lymphoblastic Leukemia (Leukemia)
class_mapping = {
    "hem": "normal",
    "all": "leukemia"
}

for fold in folds:
    for folder_name, class_name in class_mapping.items():
        folder_path = os.path.join(BASE_DATASET_PATH, fold, folder_name)

        if not os.path.exists(folder_path):
            print(f"Warning: Folder not found -> {folder_path}")
            continue

        for file_name in os.listdir(folder_path):
            if file_name.lower().endswith((".bmp", ".jpg", ".jpeg", ".png")):
                image_path = os.path.join(folder_path, file_name)
                data.append({
                    "image_path": image_path,
                    "class": class_name
                })

df = pd.DataFrame(data)

print(f"\nTotal usable blood cell images found: {len(df)}")
print("\nClass distribution:")
print(df["class"].value_counts())


# ============================================================
# 3. LABEL MAPPING & SPLIT
# ============================================================

# Index 0: Normal
# Index 1: Leukemia
label_map = {
    "normal": 0,
    "leukemia": 1
}

df["label"] = df["class"].map(label_map)

train_df, val_df = train_test_split(
    df,
    test_size=0.2,
    random_state=SEED,
    stratify=df["label"]
)

print(f"\nTraining set size: {len(train_df)}")
print(f"Validation set size: {len(val_df)}")


# ============================================================
# 4. COMPUTE CLASS WEIGHTS
# ============================================================

classes_array = np.array([0, 1])

weights = compute_class_weight(
    class_weight="balanced",
    classes=classes_array,
    y=train_df["label"]
)

class_weights = dict(zip(classes_array, weights))

print("\nComputed Class Weights:")
print(f"  Normal (0): {class_weights[0]:.4f}")
print(f"  Leukemia (1): {class_weights[1]:.4f}")


# ============================================================
# 5. DATA AUGMENTATION & GENERATORS
# ============================================================

train_datagen = ImageDataGenerator(
    rescale=1.0 / 255.0,
    rotation_range=20,
    width_shift_range=0.1,
    height_shift_range=0.1,
    zoom_range=0.15,
    horizontal_flip=True,
    vertical_flip=True,
    fill_mode="nearest"
)

val_datagen = ImageDataGenerator(
    rescale=1.0 / 255.0
)

print("\nCreating data generators...")

train_generator = train_datagen.flow_from_dataframe(
    train_df,
    x_col="image_path",
    y_col="class",
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    classes=["normal", "leukemia"],
    shuffle=True,
    seed=SEED
)

val_generator = val_datagen.flow_from_dataframe(
    val_df,
    x_col="image_path",
    y_col="class",
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    classes=["normal", "leukemia"],
    shuffle=False
)

print("\nClass Indices Mapping:")
print(train_generator.class_indices)


# ============================================================
# 6. BUILD V2 MODEL ARCHITECTURE
# ============================================================

print("\n==========================================")
print("BUILDING BLOOD CANCER V2 MOBILENETV2 MODEL")
print("==========================================")

base_model = MobileNetV2(
    weights="imagenet",
    include_top=False,
    input_shape=(IMG_SIZE, IMG_SIZE, 3)
)

base_model.trainable = False

model = Sequential([
    base_model,
    GlobalAveragePooling2D(),
    BatchNormalization(),
    Dropout(0.4),
    Dense(128, activation="relu"),
    Dropout(0.3),
    Dense(2, activation="softmax")
])

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()


# ============================================================
# 7. CALLBACKS
# ============================================================

checkpoint = ModelCheckpoint(
    MODEL_BEST_PATH,
    monitor="val_accuracy",
    save_best_only=True,
    mode="max",
    verbose=1
)

early_stopping = EarlyStopping(
    monitor="val_accuracy",
    patience=5,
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

callbacks_list = [checkpoint, early_stopping, reduce_lr]


# ============================================================
# 8. INITIAL TRAINING PHASE
# ============================================================

print("\n==========================================")
print("STARTING BLOOD V2 INITIAL TRAINING (FROZEN BACKBONE)")
print("==========================================")

history = model.fit(
    train_generator,
    validation_data=val_generator,
    epochs=12,
    class_weight=class_weights,
    callbacks=callbacks_list
)

print("\nInitial Blood V2 training completed!")


# ============================================================
# 9. FINE-TUNING PHASE
# ============================================================

print("\n==========================================")
print("STARTING BLOOD V2 FINE-TUNING PHASE")
print("==========================================")

base_model.trainable = True

# Freeze earlier layers, unfreeze top 30 layers
for layer in base_model.layers[:-30]:
    layer.trainable = False

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

fine_tune_history = model.fit(
    train_generator,
    validation_data=val_generator,
    epochs=8,
    class_weight=class_weights,
    callbacks=callbacks_list
)

print("\nBlood V2 fine-tuning completed!")


# ============================================================
# 10. SAVE FINAL MODEL
# ============================================================

model.save(MODEL_FINAL_PATH)

print("\n==============================================")
print("BLOOD CANCER V2 MODEL SAVED SUCCESSFULLY!")
print("==============================================")
print(f"Best Checkpoint: {MODEL_BEST_PATH}")
print(f"Final Model:     {MODEL_FINAL_PATH}")