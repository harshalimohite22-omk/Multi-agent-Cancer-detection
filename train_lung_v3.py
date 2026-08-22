import os
import numpy as np
import pandas as pd
import tensorflow as tf

from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight

from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras import layers, models
from tensorflow.keras.callbacks import (
    EarlyStopping,
    ReduceLROnPlateau,
    ModelCheckpoint
)


# ============================================================
# SETTINGS
# ============================================================

IMG_SIZE = 224
BATCH_SIZE = 16
SEED = 42

# ORIGINAL DATASET ONLY
ORIGINAL_PATH = "dataset/lung/IQOTH_NCCD"

# MODEL OUTPUT
MODEL_PATH = "models/lung_cancer_model_v3.keras"
BEST_MODEL_PATH = "models/lung_cancer_model_v3_best.keras"


# ============================================================
# CREATE MODEL DIRECTORY
# ============================================================

os.makedirs("models", exist_ok=True)


# ============================================================
# COLLECT ORIGINAL IQOTH-NCCD IMAGES ONLY
# ============================================================

data = []

folder_mapping = {
    "Bengin cases": "benign",
    "Malignant cases": "malignant",
    "Normal cases": "normal"
}

for folder_name, class_name in folder_mapping.items():

    folder_path = os.path.join(
        ORIGINAL_PATH,
        folder_name
    )

    if not os.path.exists(folder_path):
        print("Folder not found:", folder_path)
        continue

    for file_name in os.listdir(folder_path):

        if file_name.lower().endswith(
            (".jpg", ".jpeg", ".png")
        ):

            image_path = os.path.join(
                folder_path,
                file_name
            )

            data.append({
                "filename": image_path,
                "class": class_name
            })


# ============================================================
# CREATE DATAFRAME
# ============================================================

df = pd.DataFrame(data)

print("\n==========================================")
print("LUNG V3 DATASET")
print("==========================================")

print("\nTotal images:", len(df))

print("\nClass distribution:")
print(df["class"].value_counts())


# ============================================================
# LABEL MAPPING
# ============================================================

class_names = [
    "benign",
    "malignant",
    "normal"
]

label_mapping = {
    "benign": 0,
    "malignant": 1,
    "normal": 2
}

df["label"] = df["class"].map(label_mapping)

print("\nLabel mapping:")
print(label_mapping)


# ============================================================
# TRAIN / VALIDATION SPLIT
# ============================================================

train_df, val_df = train_test_split(
    df,
    test_size=0.20,
    random_state=SEED,
    stratify=df["label"]
)

print("\nTraining images:", len(train_df))
print("Validation images:", len(val_df))


# ============================================================
# CLASS WEIGHTS
# ============================================================

class_weights_array = compute_class_weight(
    class_weight="balanced",
    classes=np.array([0, 1, 2]),
    y=train_df["label"]
)

class_weights = {
    i: float(weight)
    for i, weight in enumerate(class_weights_array)
}

print("\nClass weights:")
print(class_weights)


# ============================================================
# DATA GENERATORS
# ============================================================

train_datagen = ImageDataGenerator(
    rescale=1.0 / 255.0,
    rotation_range=15,
    width_shift_range=0.10,
    height_shift_range=0.10,
    zoom_range=0.10,
    horizontal_flip=True
)

val_datagen = ImageDataGenerator(
    rescale=1.0 / 255.0
)


train_generator = train_datagen.flow_from_dataframe(
    train_df,
    x_col="filename",
    y_col="class",
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    shuffle=True,
    seed=SEED
)


val_generator = val_datagen.flow_from_dataframe(
    val_df,
    x_col="filename",
    y_col="class",
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    shuffle=False
)


print("\nLung V3 image pipeline created successfully!")


# ============================================================
# MOBILE NET V2 BASE MODEL
# ============================================================

base_model = MobileNetV2(
    weights="imagenet",
    include_top=False,
    input_shape=(IMG_SIZE, IMG_SIZE, 3)
)

# Freeze base model initially
base_model.trainable = False


# ============================================================
# BUILD V3 MODEL
# ============================================================

model = models.Sequential([

    base_model,

    layers.GlobalAveragePooling2D(),

    layers.BatchNormalization(),

    layers.Dropout(0.30),

    layers.Dense(
        128,
        activation="relu"
    ),

    layers.Dropout(0.30),

    layers.Dense(
        3,
        activation="softmax"
    )
])


model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=0.001
    ),

    loss="categorical_crossentropy",

    metrics=["accuracy"]
)


print("\n==========================================")
print("LUNG V3 MODEL")
print("==========================================")

model.summary()


# ============================================================
# CALLBACKS
# ============================================================

checkpoint = ModelCheckpoint(
    BEST_MODEL_PATH,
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


# ============================================================
# INITIAL TRAINING
# ============================================================

print("\n==========================================")
print("STARTING LUNG V3 INITIAL TRAINING")
print("==========================================")

history = model.fit(
    train_generator,

    validation_data=val_generator,

    epochs=15,

    class_weight=class_weights,

    callbacks=[
        checkpoint,
        early_stopping,
        reduce_lr
    ]
)


print("\nInitial Lung V3 training completed!")


# ============================================================
# LOAD BEST MODEL
# ============================================================

print("\nLoading best V3 model...")

model = tf.keras.models.load_model(
    BEST_MODEL_PATH
)


# ============================================================
# FINE-TUNING
# ============================================================

print("\n==========================================")
print("STARTING LUNG V3 FINE-TUNING")
print("==========================================")


base_model = model.layers[0]

base_model.trainable = True


# Freeze most layers
for layer in base_model.layers[:-30]:
    layer.trainable = False


model.compile(

    optimizer=tf.keras.optimizers.Adam(
        learning_rate=1e-5
    ),

    loss="categorical_crossentropy",

    metrics=["accuracy"]
)


fine_tune_history = model.fit(

    train_generator,

    validation_data=val_generator,

    epochs=10,

    class_weight=class_weights,

    callbacks=[
        checkpoint,
        early_stopping,
        reduce_lr
    ]
)


print("\nLung V3 fine-tuning completed!")


# ============================================================
# SAVE FINAL MODEL
# ============================================================

model.save(MODEL_PATH)


print("\n==========================================")
print("LUNG V3 MODEL SAVED SUCCESSFULLY")
print("==========================================")

print("Best model:")
print(BEST_MODEL_PATH)

print("\nFinal model:")
print(MODEL_PATH)

print("\nTraining completed successfully!")