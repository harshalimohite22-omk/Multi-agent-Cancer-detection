import os
import numpy as np
import pandas as pd
import tensorflow as tf

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score
)

from tensorflow.keras.preprocessing.image import ImageDataGenerator


# ============================================================
# SETTINGS
# ============================================================

IMG_SIZE = 224
BATCH_SIZE = 16
SEED = 42

ORIGINAL_PATH = "dataset/lung/IQOTH_NCCD"

BEST_MODEL_PATH = "models/lung_cancer_model_v3_best.keras"

class_names = ["benign", "malignant", "normal"]

label_mapping = {
    "benign": 0,
    "malignant": 1,
    "normal": 2
}


# ============================================================
# COLLECT ORIGINAL DATASET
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

df["label"] = df["class"].map(label_mapping)

print("\n==========================================")
print("LUNG V3 MODEL EVALUATION")
print("==========================================")

print("\nTotal original images:", len(df))

print("\nClass distribution:")
print(df["class"].value_counts())


# ============================================================
# SAME VALIDATION SPLIT AS TRAINING
# ============================================================

from sklearn.model_selection import train_test_split

train_df, val_df = train_test_split(
    df,
    test_size=0.20,
    random_state=SEED,
    stratify=df["label"]
)

print("\nTraining images:", len(train_df))
print("Validation images:", len(val_df))


# ============================================================
# VALIDATION DATA GENERATOR
# SAME PREPROCESSING AS TRAINING
# ============================================================

val_datagen = ImageDataGenerator(
    rescale=1.0 / 255.0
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


# ============================================================
# LOAD BEST V3 MODEL
# ============================================================

print("\nLoading Lung V3 best model...")

model = tf.keras.models.load_model(
    BEST_MODEL_PATH
)

print("Lung V3 model loaded successfully!")


# ============================================================
# MODEL EVALUATION
# ============================================================

print("\n==========================================")
print("VALIDATION EVALUATION")
print("==========================================")

loss, accuracy = model.evaluate(
    val_generator,
    verbose=1
)

print("\nValidation Loss:", round(loss, 4))
print("Validation Accuracy:", round(accuracy * 100, 2), "%")


# ============================================================
# PREDICTIONS
# ============================================================

print("\nGenerating predictions...")

predictions = model.predict(
    val_generator,
    verbose=1
)

y_pred = np.argmax(
    predictions,
    axis=1
)

y_true = val_generator.classes


# ============================================================
# CLASSIFICATION REPORT
# ============================================================

print("\n==========================================")
print("CLASSIFICATION REPORT")
print("==========================================")

print(
    classification_report(
        y_true,
        y_pred,
        target_names=[
            "Benign",
            "Malignant",
            "Normal"
        ],
        digits=4
    )
)


# ============================================================
# CONFUSION MATRIX
# ============================================================

cm = confusion_matrix(
    y_true,
    y_pred
)

print("\n==========================================")
print("CONFUSION MATRIX")
print("==========================================")

print("\nRows = Actual")
print("Columns = Predicted")

print("\n              Benign  Malignant  Normal")

print(
    f"Benign       {cm[0][0]:6d}  "
    f"{cm[0][1]:9d}  "
    f"{cm[0][2]:6d}"
)

print(
    f"Malignant    {cm[1][0]:6d}  "
    f"{cm[1][1]:9d}  "
    f"{cm[1][2]:6d}"
)

print(
    f"Normal       {cm[2][0]:6d}  "
    f"{cm[2][1]:9d}  "
    f"{cm[2][2]:6d}"
)


# ============================================================
# CLASS-WISE ACCURACY
# ============================================================

print("\n==========================================")
print("CLASS-WISE RESULTS")
print("==========================================")

for i, class_name in enumerate(
    ["Benign", "Malignant", "Normal"]
):

    total = np.sum(cm[i])

    correct = cm[i][i]

    class_accuracy = (
        correct / total * 100
        if total > 0 else 0
    )

    print(
        f"{class_name}: "
        f"{correct}/{total} = "
        f"{class_accuracy:.2f}%"
    )


# ============================================================
# FINAL
# ============================================================

print("\n==========================================")
print("LUNG V3 EVALUATION COMPLETED")
print("==========================================")