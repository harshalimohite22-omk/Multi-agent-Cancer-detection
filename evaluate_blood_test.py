import os
import numpy as np
import pandas as pd
import tensorflow as tf

from PIL import Image
from sklearn.metrics import classification_report, confusion_matrix


# ============================================================
# SETTINGS
# ============================================================

IMG_SIZE = 224
MODEL_PATH = "models/blood_cancer_model_v1_best.keras"

BASE_PATH = "dataset/blood/C-NMC_Leukemia"

IMAGE_PATH = os.path.join(
    BASE_PATH,
    "validation_data",
    "C-NMC_test_prelim_phase_data"
)

CSV_PATH = os.path.join(
    BASE_PATH,
    "validation_data",
    "C-NMC_test_prelim_phase_data_labels.csv"
)


# ============================================================
# START
# ============================================================

print("\n==========================================")
print("BLOOD CANCER INDEPENDENT EVALUATION")
print("==========================================")

print("\nChecking paths...")

print("Image folder:")
print(IMAGE_PATH)

print("\nCSV file:")
print(CSV_PATH)

print("\nModel:")
print(MODEL_PATH)


# ============================================================
# CHECK PATHS
# ============================================================

if not os.path.exists(IMAGE_PATH):
    print("\nERROR: Image folder not found!")
    exit()

if not os.path.exists(CSV_PATH):
    print("\nERROR: CSV file not found!")
    exit()

if not os.path.exists(MODEL_PATH):
    print("\nERROR: Blood cancer model not found!")
    exit()

print("\nAll paths verified successfully!")


# ============================================================
# LOAD CSV
# ============================================================

print("\n==========================================")
print("LOADING LABELS")
print("==========================================")

df = pd.read_csv(CSV_PATH)

print("\nCSV columns:")
print(df.columns.tolist())

print("\nFirst 5 rows:")
print(df.head())

print("\nNumber of labeled images:")
print(len(df))


# ============================================================
# CHECK REQUIRED COLUMNS
# ============================================================

if "new_names" not in df.columns:
    print("\nERROR: 'new_names' column not found in CSV.")
    exit()

if "labels" not in df.columns:
    print("\nERROR: 'labels' column not found in CSV.")
    exit()


# ============================================================
# DISPLAY LABEL DISTRIBUTION
# ============================================================

print("\n==========================================")
print("LABEL DISTRIBUTION")
print("==========================================")

print(df["labels"].value_counts())


# ============================================================
# CREATE IMAGE PATHS
# ============================================================

image_paths = []
labels = []

for _, row in df.iterrows():

    filename = str(row["new_names"])
    label = int(row["labels"])

    image_file = os.path.join(
        IMAGE_PATH,
        filename
    )

    if os.path.exists(image_file):

        image_paths.append(image_file)
        labels.append(label)


print("\nImages found:", len(image_paths))


# ============================================================
# LOAD IMAGES
# ============================================================

print("\n==========================================")
print("LOADING TEST IMAGES")
print("==========================================")

X = []
y = []

for i, image_path in enumerate(image_paths):

    try:

        image = Image.open(image_path).convert("RGB")

        image = image.resize(
            (IMG_SIZE, IMG_SIZE)
        )

        image = np.array(image)

        image = image.astype("float32") / 255.0

        X.append(image)

        y.append(labels[i])

    except Exception as e:

        print(
            f"Could not load image: {image_path}"
        )

        print("Error:", e)


X = np.array(X)
y = np.array(y)


print("\nImages loaded successfully!")

print("X shape:", X.shape)
print("y shape:", y.shape)


# ============================================================
# LOAD MODEL
# ============================================================

print("\n==========================================")
print("LOADING BLOOD CANCER MODEL")
print("==========================================")

model = tf.keras.models.load_model(
    MODEL_PATH
)

print("\nBlood cancer model loaded successfully!")


# ============================================================
# MODEL INFORMATION
# ============================================================

print("\nModel output shape:")
print(model.output_shape)


# ============================================================
# CREATE ONE-HOT LABELS
# ============================================================

y_one_hot = tf.keras.utils.to_categorical(
    y,
    num_classes=2
)


# ============================================================
# EVALUATE MODEL
# ============================================================

print("\n==========================================")
print("EVALUATING INDEPENDENT TEST DATA")
print("==========================================")

loss, accuracy = model.evaluate(
    X,
    y_one_hot,
    batch_size=16,
    verbose=1
)


# ============================================================
# RESULT
# ============================================================

print("\n==========================================")
print("INDEPENDENT TEST RESULT")
print("==========================================")

print(
    f"Test Loss: {loss:.4f}"
)

print(
    f"Test Accuracy: {accuracy * 100:.2f}%"
)


# ============================================================
# PREDICTIONS
# ============================================================

print("\n==========================================")
print("GENERATING PREDICTIONS")
print("==========================================")

predictions = model.predict(
    X,
    batch_size=16,
    verbose=1
)

y_pred = np.argmax(
    predictions,
    axis=1
)


# ============================================================
# CLASS NAMES
# ============================================================

class_names = [
    "Normal",
    "Leukemia"
]


# ============================================================
# CLASSIFICATION REPORT
# ============================================================

print("\n==========================================")
print("CLASSIFICATION REPORT")
print("==========================================")

print(
    classification_report(
        y,
        y_pred,
        target_names=class_names,
        digits=4
    )
)


# ============================================================
# CONFUSION MATRIX
# ============================================================

print("\n==========================================")
print("CONFUSION MATRIX")
print("==========================================")

print("Rows = Actual")
print("Columns = Predicted")

print("\n              Normal  Leukemia")

cm = confusion_matrix(
    y,
    y_pred
)

print(cm)


# ============================================================
# CLASS-WISE ACCURACY
# ============================================================

print("\n==========================================")
print("CLASS-WISE RESULTS")
print("==========================================")

for i, class_name in enumerate(class_names):

    actual_count = np.sum(y == i)

    correct_count = np.sum(
        (y == i) & (y_pred == i)
    )

    if actual_count > 0:

        class_accuracy = (
            correct_count / actual_count
        ) * 100

        print(
            f"{class_name}: "
            f"{correct_count}/{actual_count} "
            f"= {class_accuracy:.2f}%"
        )


# ============================================================
# FINAL
# ============================================================

print("\n==========================================")
print("INDEPENDENT BLOOD EVALUATION COMPLETED")
print("==========================================")