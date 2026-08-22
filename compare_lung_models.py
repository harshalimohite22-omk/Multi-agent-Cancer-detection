import os
import pandas as pd
import numpy as np
import tensorflow as tf

from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix

from tensorflow.keras.preprocessing.image import ImageDataGenerator


# ============================================================
# 1. PREPARE THE SAME DATASET SPLIT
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

label_map = {
    "benign": 0,
    "malignant": 1,
    "normal": 2
}

df["label"] = df["class"].map(label_map)


# IMPORTANT:
# Same random_state and stratification as training
train_df, val_df = train_test_split(
    df,
    test_size=0.2,
    random_state=42,
    stratify=df["label"]
)


print("Total images:", len(df))
print("Training images:", len(train_df))
print("Validation images:", len(val_df))


# ============================================================
# 2. CREATE VALIDATION IMAGE GENERATOR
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
# 3. LOAD ORIGINAL MODEL
# ============================================================

print("\nLoading original model...")

original_model = tf.keras.models.load_model(
    "models/lung_cancer_model.keras"
)

print("Original model loaded successfully!")


# ============================================================
# 4. LOAD IMPROVED MODEL
# ============================================================

print("\nLoading improved model...")

improved_model = tf.keras.models.load_model(
    "models/lung_cancer_model_improved.keras"
)

print("Improved model loaded successfully!")


# ============================================================
# 5. GET TRUE LABELS
# ============================================================

true_labels = val_generator.labels


# ============================================================
# 6. ORIGINAL MODEL PREDICTIONS
# ============================================================

print("\nEvaluating original model...")

original_predictions = original_model.predict(
    val_generator,
    verbose=1
)

original_predicted_labels = np.argmax(
    original_predictions,
    axis=1
)


# ============================================================
# 7. IMPROVED MODEL PREDICTIONS
# ============================================================

print("\nEvaluating improved model...")

# Reset generator
val_generator.reset()

improved_predictions = improved_model.predict(
    val_generator,
    verbose=1
)

improved_predicted_labels = np.argmax(
    improved_predictions,
    axis=1
)


# ============================================================
# 8. CLASS NAMES
# ============================================================

class_names = [
    "Benign",
    "Malignant",
    "Normal"
]


# ============================================================
# 9. ORIGINAL MODEL RESULTS
# ============================================================

print("\n")
print("=" * 60)
print("ORIGINAL MODEL RESULTS")
print("=" * 60)

print("\nClassification Report:\n")

print(
    classification_report(
        true_labels,
        original_predicted_labels,
        target_names=class_names,
        digits=4
    )
)

print("Confusion Matrix:")
print(
    confusion_matrix(
        true_labels,
        original_predicted_labels
    )
)


# ============================================================
# 10. IMPROVED MODEL RESULTS
# ============================================================

print("\n")
print("=" * 60)
print("IMPROVED MODEL RESULTS")
print("=" * 60)

print("\nClassification Report:\n")

print(
    classification_report(
        true_labels,
        improved_predicted_labels,
        target_names=class_names,
        digits=4
    )
)

print("Confusion Matrix:")
print(
    confusion_matrix(
        true_labels,
        improved_predicted_labels
    )
)


# ============================================================
# 11. OVERALL ACCURACY COMPARISON
# ============================================================

original_accuracy = np.mean(
    original_predicted_labels == true_labels
)

improved_accuracy = np.mean(
    improved_predicted_labels == true_labels
)


print("\n")
print("=" * 60)
print("FINAL COMPARISON")
print("=" * 60)

print(
    f"\nOriginal model accuracy: "
    f"{original_accuracy * 100:.2f}%"
)

print(
    f"Improved model accuracy: "
    f"{improved_accuracy * 100:.2f}%"
)


# ============================================================
# 12. PER-CLASS ACCURACY
# ============================================================

print("\nPer-class accuracy:")

for class_id, class_name in enumerate(class_names):

    class_indices = np.where(true_labels == class_id)[0]

    original_class_accuracy = np.mean(
        original_predicted_labels[class_indices] == class_id
    )

    improved_class_accuracy = np.mean(
        improved_predicted_labels[class_indices] == class_id
    )

    print(f"\n{class_name}:")
    print(
        f"  Original: "
        f"{original_class_accuracy * 100:.2f}%"
    )

    print(
        f"  Improved: "
        f"{improved_class_accuracy * 100:.2f}%"
    )


print("\nComparison completed successfully!")