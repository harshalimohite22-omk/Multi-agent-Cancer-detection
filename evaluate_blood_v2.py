import os
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix

IMG_SIZE = 224
BATCH_SIZE = 16

IMAGE_FOLDER = r"dataset\blood\C-NMC_Leukemia\validation_data\C-NMC_test_prelim_phase_data"

CSV_PATH = r"dataset\blood\C-NMC_Leukemia\validation_data\C-NMC_test_prelim_phase_data_labels.csv"

MODEL_PATH = r"models\blood_cancer_model_v2_best.keras"

print("\n==========================================")
print("BLOOD CANCER V2 EVALUATION")
print("==========================================")

# Check paths
print("\nChecking paths...")

if not os.path.exists(IMAGE_FOLDER):
    print("ERROR: Image folder not found:", IMAGE_FOLDER)
    exit()

if not os.path.exists(CSV_PATH):
    print("ERROR: CSV file not found:", CSV_PATH)
    exit()

if not os.path.exists(MODEL_PATH):
    print("ERROR: V2 model not found:", MODEL_PATH)
    exit()

print("All paths verified successfully!")

# Load CSV
df = pd.read_csv(CSV_PATH)

print("\nCSV columns:")
print(df.columns.tolist())

print("\nFirst 5 rows:")
print(df.head())

# Prepare paths and labels
df["filepath"] = df["new_names"].apply(
    lambda x: os.path.join(IMAGE_FOLDER, x)
)

df["label"] = df["labels"].astype(int)

print("\nTotal labeled images:", len(df))

print("\nLabel distribution:")
print(df["label"].value_counts().sort_index())

# Check missing images
missing = df[~df["filepath"].apply(os.path.exists)]

print("\nMissing images:", len(missing))

if len(missing) > 0:
    print("ERROR: Missing images detected.")
    print(missing.head())
    exit()

# Load images
X = []
y = []

print("\nLoading images...")

for _, row in df.iterrows():

    image = tf.keras.utils.load_img(
        row["filepath"],
        target_size=(IMG_SIZE, IMG_SIZE)
    )

    image = tf.keras.utils.img_to_array(image)

    image = image / 255.0

    X.append(image)
    y.append(row["label"])

X = np.array(X, dtype=np.float32)
y = np.array(y, dtype=np.int32)

print("\nImages loaded successfully!")

print("X shape:", X.shape)
print("y shape:", y.shape)

# Load V2 model
print("\nLoading Blood Cancer V2 model...")

model = tf.keras.models.load_model(MODEL_PATH)

print("Blood Cancer V2 model loaded successfully!")

print("\nModel output shape:")
print(model.output_shape)

# Evaluate
print("\n==========================================")
print("MODEL EVALUATION")
print("==========================================")

y_one_hot = tf.keras.utils.to_categorical(y, num_classes=2)

loss, accuracy = model.evaluate(
    X,
    y_one_hot,
    batch_size=BATCH_SIZE,
    verbose=1
)

print("\nTest Loss:", round(loss, 4))
print("Test Accuracy:", round(accuracy * 100, 2), "%")

# Predictions
print("\nGenerating predictions...")

predictions = model.predict(
    X,
    batch_size=BATCH_SIZE,
    verbose=1
)

predicted_classes = np.argmax(predictions, axis=1)

# Classification report
print("\n==========================================")
print("CLASSIFICATION REPORT")
print("==========================================")

print(
    classification_report(
        y,
        predicted_classes,
        target_names=["Normal", "Leukemia"],
        digits=4
    )
)

# Confusion matrix
cm = confusion_matrix(y, predicted_classes)

print("\n==========================================")
print("CONFUSION MATRIX")
print("==========================================")

print("Rows = Actual")
print("Columns = Predicted")

print("\n             Normal  Leukemia")
print(cm)

# Class-wise accuracy
normal_total = cm[0].sum()
leukemia_total = cm[1].sum()

normal_correct = cm[0][0]
leukemia_correct = cm[1][1]

normal_accuracy = normal_correct / normal_total
leukemia_accuracy = leukemia_correct / leukemia_total

print("\n==========================================")
print("CLASS-WISE PERFORMANCE")
print("==========================================")

print(
    f"Normal: {normal_correct}/{normal_total} "
    f"= {normal_accuracy * 100:.2f}%"
)

print(
    f"Leukemia: {leukemia_correct}/{leukemia_total} "
    f"= {leukemia_accuracy * 100:.2f}%"
)

print("\n==========================================")
print("V2 EVALUATION COMPLETED")
print("==========================================")