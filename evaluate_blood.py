import os
import numpy as np
import pandas as pd
import tensorflow as tf

from sklearn.metrics import classification_report, confusion_matrix
from tensorflow.keras.preprocessing.image import ImageDataGenerator


# ============================================================
# SETTINGS
# ============================================================

IMG_SIZE = 224
BATCH_SIZE = 16
SEED = 42

DATASET_PATH = "dataset/blood/C-NMC_Leukemia/training_data"

MODEL_PATH = "models/blood_cancer_model_v1_best.keras"


# ============================================================
# COLLECT DATASET
# ============================================================

data = []

folds = ["fold_0", "fold_1", "fold_2"]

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

        if not os.path.exists(folder_path):
            print("Folder not found:", folder_path)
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
print("BLOOD CANCER EVALUATION")
print("==========================================")

print("\nTotal images:", len(df))

print("\nClass distribution:")
print(df["class"].value_counts())


# ============================================================
# LOAD MODEL
# ============================================================

print("\nLoading Blood Cancer best model...")

model = tf.keras.models.load_model(MODEL_PATH)

print("Blood Cancer model loaded successfully!")


# ============================================================
# DATA GENERATOR
# ============================================================

datagen = ImageDataGenerator(
    rescale=1.0 / 255.0
)

generator = datagen.flow_from_dataframe(

    df,

    x_col="filename",

    y_col="class",

    target_size=(IMG_SIZE, IMG_SIZE),

    batch_size=BATCH_SIZE,

    class_mode="categorical",

    classes=["leukemia", "normal"],

    shuffle=False
)


# ============================================================
# MODEL EVALUATION
# ============================================================

print("\nEvaluating model...")

loss, accuracy = model.evaluate(generator)

print("\n==========================================")
print("BLOOD CANCER MODEL PERFORMANCE")
print("==========================================")

print(f"\nEvaluation Loss: {loss:.4f}")

print(f"Evaluation Accuracy: {accuracy * 100:.2f}%")


# ============================================================
# PREDICTIONS
# ============================================================

print("\nGenerating predictions...")

predictions = model.predict(generator)

y_pred = np.argmax(predictions, axis=1)

y_true = generator.classes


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
        target_names=["Leukemia", "Normal"]
    )
)


# ============================================================
# CONFUSION MATRIX
# ============================================================

cm = confusion_matrix(y_true, y_pred)

print("\n==========================================")
print("CONFUSION MATRIX")
print("==========================================")

print("Rows = Actual")
print("Columns = Predicted\n")

print("             Leukemia   Normal")

print(
    f"Leukemia      {cm[0][0]:5d}     {cm[0][1]:5d}"
)

print(
    f"Normal        {cm[1][0]:5d}     {cm[1][1]:5d}"
)


# ============================================================
# CLASS-WISE ACCURACY
# ============================================================

print("\n==========================================")
print("CLASS-WISE PERFORMANCE")
print("==========================================")

leukemia_total = cm[0][0] + cm[0][1]
normal_total = cm[1][0] + cm[1][1]

leukemia_accuracy = cm[0][0] / leukemia_total
normal_accuracy = cm[1][1] / normal_total

print(
    f"\nLeukemia: {cm[0][0]}/{leukemia_total} = "
    f"{leukemia_accuracy * 100:.2f}%"
)

print(
    f"Normal: {cm[1][1]}/{normal_total} = "
    f"{normal_accuracy * 100:.2f}%"
)

print("\n==========================================")
print("BLOOD MODEL EVALUATION COMPLETED")
print("==========================================")