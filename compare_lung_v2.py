import os
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator


# ============================================================
# 1. DATASET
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

            data.append({
                "image_path": os.path.join(folder_path, file_name),
                "class": class_name
            })


df = pd.DataFrame(data)

print("Total images:", len(df))


# ============================================================
# 2. LABELS
# ============================================================

label_map = {
    "benign": 0,
    "malignant": 1,
    "normal": 2
}

df["label"] = df["class"].map(label_map)


# ============================================================
# 3. SAME TRAIN/VALIDATION SPLIT
# ============================================================

train_df, val_df = train_test_split(
    df,
    test_size=0.2,
    random_state=42,
    stratify=df["label"]
)

print("Training images:", len(train_df))
print("Validation images:", len(val_df))


# ============================================================
# 4. VALIDATION DATA
# ============================================================

IMG_SIZE = 224
BATCH_SIZE = 16

val_datagen = ImageDataGenerator(
    rescale=1.0 / 255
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


# ============================================================
# 5. LOAD MODELS
# ============================================================

print("\nLoading original model...")

original_model = tf.keras.models.load_model(
    "models/lung_cancer_model.keras"
)

print("Original model loaded successfully!")


print("\nLoading improved model...")

improved_model = tf.keras.models.load_model(
    "models/lung_cancer_model_improved.keras"
)

print("Improved model loaded successfully!")


print("\nLoading V2 best model...")

v2_model = tf.keras.models.load_model(
    "models/lung_cancer_model_v2_best.keras"
)

print("V2 best model loaded successfully!")


# ============================================================
# 6. TRUE LABELS
# ============================================================

true_labels = val_df["label"].values


# ============================================================
# 7. FUNCTION TO EVALUATE MODEL
# ============================================================

def evaluate_model(model, model_name):

    print("\n")
    print("=" * 60)
    print(model_name)
    print("=" * 60)

    predictions = model.predict(
        val_generator,
        verbose=1
    )

    predicted_labels = np.argmax(
        predictions,
        axis=1
    )

    accuracy = accuracy_score(
        true_labels,
        predicted_labels
    )

    print("\nAccuracy:")
    print(f"{accuracy * 100:.2f}%")

    print("\nClassification Report:")

    print(
        classification_report(
            true_labels,
            predicted_labels,

            labels=[0, 1, 2],

            target_names=[
                "Benign",
                "Malignant",
                "Normal"
            ],

            digits=4
        )
    )

    print("Confusion Matrix:")

    print(
        confusion_matrix(
            true_labels,
            predicted_labels,

            labels=[0, 1, 2]
        )
    )

    return accuracy


# ============================================================
# 8. EVALUATE ALL THREE MODELS
# ============================================================

original_accuracy = evaluate_model(
    original_model,
    "ORIGINAL MODEL"
)

improved_accuracy = evaluate_model(
    improved_model,
    "IMPROVED MODEL"
)

v2_accuracy = evaluate_model(
    v2_model,
    "V2 BEST MODEL"
)


# ============================================================
# 9. FINAL COMPARISON
# ============================================================

print("\n")
print("=" * 60)
print("FINAL MODEL COMPARISON")
print("=" * 60)

print(
    f"\nOriginal model accuracy:  {original_accuracy * 100:.2f}%"
)

print(
    f"Improved model accuracy:  {improved_accuracy * 100:.2f}%"
)

print(
    f"V2 best model accuracy:   {v2_accuracy * 100:.2f}%"
)


# ============================================================
# 10. BEST MODEL
# ============================================================

accuracies = {
    "Original": original_accuracy,
    "Improved": improved_accuracy,
    "V2 Best": v2_accuracy
}

best_model = max(
    accuracies,
    key=accuracies.get
)

print("\nBest model:")
print(best_model)

print("\nComparison completed successfully!")