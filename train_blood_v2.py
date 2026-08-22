import os
import numpy as np
import pandas as pd
import tensorflow as tf

from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight

from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras import layers, models
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint


# ============================================================
# SETTINGS
# ============================================================

IMG_SIZE = 224
BATCH_SIZE = 16
SEED = 42

DATASET_PATH = r"dataset\blood\C-NMC_Leukemia\training_data"

MODEL_PATH = r"models\blood_cancer_model_v2.keras"
BEST_MODEL_PATH = r"models\blood_cancer_model_v2_best.keras"

os.makedirs("models", exist_ok=True)

np.random.seed(SEED)
tf.random.set_seed(SEED)


# ============================================================
# COLLECT DATA
# ============================================================

data = []

folds = ["fold_0", "fold_1", "fold_2"]

# IMPORTANT:
# all = Leukemia
# hem = Normal

class_mapping = {
    "all": "leukemia",
    "hem": "normal"
}

for fold in folds:

    for folder_name, class_name in class_mapping.items():

        folder_path = os.path.join(
            DATASET_PATH,
            fold,
            folder_name
        )

        print("Scanning:", folder_path)

        if not os.path.exists(folder_path):
            print("WARNING - Folder not found:", folder_path)
            continue

        for file_name in os.listdir(folder_path):

            if file_name.lower().endswith(
                (".bmp", ".jpg", ".jpeg", ".png")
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
# DATAFRAME
# ============================================================

df = pd.DataFrame(data)

print("\n==========================================")
print("BLOOD CANCER DATASET V2")
print("==========================================")

print("Total images:", len(df))

if len(df) == 0:
    raise ValueError("NO IMAGES FOUND. CHECK DATASET PATH.")

print("\nClass distribution:")
print(df["class"].value_counts())


# ============================================================
# LABELS
# ============================================================

# Keras categorical labels
# leukemia = 0
# normal = 1

label_mapping = {
    "leukemia": 0,
    "normal": 1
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
    stratify=df["class"]
)

print("\nTraining images:", len(train_df))
print("Validation images:", len(val_df))

print("\nTraining distribution:")
print(train_df["class"].value_counts())

print("\nValidation distribution:")
print(val_df["class"].value_counts())


# ============================================================
# CLASS WEIGHTS
# ============================================================

classes = np.array([0, 1])

class_weights_array = compute_class_weight(
    class_weight="balanced",
    classes=classes,
    y=train_df["label"]
)

class_weights = {
    int(classes[i]): float(class_weights_array[i])
    for i in range(len(classes))
}

print("\nClass weights:")
print(class_weights)


# ============================================================
# IMAGE GENERATORS
# ============================================================

train_datagen = ImageDataGenerator(
    rescale=1.0 / 255.0,
    rotation_range=10,
    width_shift_range=0.08,
    height_shift_range=0.08,
    zoom_range=0.10,
    horizontal_flip=True,
    fill_mode="nearest"
)

val_datagen = ImageDataGenerator(
    rescale=1.0 / 255.0
)


train_generator = train_datagen.flow_from_dataframe(
    dataframe=train_df,
    x_col="filename",
    y_col="class",
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    classes=["leukemia", "normal"],
    shuffle=True,
    seed=SEED
)


val_generator = val_datagen.flow_from_dataframe(
    dataframe=val_df,
    x_col="filename",
    y_col="class",
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    classes=["leukemia", "normal"],
    shuffle=False
)


print("\n==========================================")
print("GENERATOR CLASS INDICES")
print("==========================================")

print(train_generator.class_indices)


# ============================================================
# MOBILE NET V2
# ============================================================

print("\nLoading MobileNetV2...")

base_model = MobileNetV2(
    weights="imagenet",
    include_top=False,
    input_shape=(IMG_SIZE, IMG_SIZE, 3)
)

base_model.trainable = False


# ============================================================
# BUILD MODEL
# ============================================================

model = models.Sequential([

    base_model,

    layers.GlobalAveragePooling2D(),

    layers.BatchNormalization(),

    layers.Dropout(0.40),

    layers.Dense(
        128,
        activation="relu"
    ),

    layers.Dropout(0.30),

    layers.Dense(
        2,
        activation="softmax"
    )
])


# ============================================================
# COMPILE
# ============================================================

model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=0.0005
    ),

    loss="categorical_crossentropy",

    metrics=["accuracy"]
)


print("\n==========================================")
print("BLOOD CANCER V2 MODEL")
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
print("STARTING BLOOD CANCER V2 TRAINING")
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


print("\nInitial training completed!")


# ============================================================
# LOAD BEST MODEL
# ============================================================

print("\nLoading best V2 model...")

model = tf.keras.models.load_model(
    BEST_MODEL_PATH
)


# ============================================================
# FINE-TUNING
# ============================================================

print("\n==========================================")
print("STARTING BLOOD CANCER V2 FINE-TUNING")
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


print("\nFine-tuning completed!")


# ============================================================
# SAVE FINAL MODEL
# ============================================================

model.save(MODEL_PATH)


print("\n==========================================")
print("BLOOD CANCER V2 MODEL SAVED")
print("==========================================")

print("\nBest model:")
print(BEST_MODEL_PATH)

print("\nFinal model:")
print(MODEL_PATH)

print("\n==========================================")
print("TRAINING COMPLETED SUCCESSFULLY")
print("==========================================")