import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing import image

# ============================================================
# SETTINGS
# ============================================================

MODEL_PATH = "models/lung_cancer_model_v3_best.keras"
TEST_PATH = "dataset/lung/external_train"

IMG_SIZE = 224

classes = {
    "benign": 0,
    "malignant": 1,
    "normal": 2
}

class_names = {
    0: "Benign",
    1: "Malignant",
    2: "Normal"
}

# ============================================================
# LOAD MODEL
# ============================================================

print("\nLoading Lung V3 model...")

model = tf.keras.models.load_model(MODEL_PATH)

print("Lung V3 model loaded successfully!")

# ============================================================
# VARIABLES
# ============================================================

total = 0
correct = 0

class_correct = {
    "benign": 0,
    "malignant": 0,
    "normal": 0
}

class_total = {
    "benign": 0,
    "malignant": 0,
    "normal": 0
}

# ============================================================
# TEST EXTERNAL DATASET
# ============================================================

print("\n==========================================")
print("LUNG V3 EXTERNAL DATASET TEST")
print("==========================================")

for folder_name, true_label in classes.items():

    folder_path = os.path.join(TEST_PATH, folder_name)

    print("\n==========================================")
    print(f"ACTUAL CLASS: {folder_name.upper()}")
    print("==========================================")

    if not os.path.exists(folder_path):
        print("Folder not found:", folder_path)
        continue

    files = [
        f for f in os.listdir(folder_path)
        if f.lower().endswith((".jpg", ".jpeg", ".png"))
    ]

    files.sort()

    for file_name in files:

        image_path = os.path.join(
            folder_path,
            file_name
        )

        # Load image
        img = image.load_img(
            image_path,
            target_size=(IMG_SIZE, IMG_SIZE)
        )

        img_array = image.img_to_array(img)

        img_array = img_array / 255.0

        img_array = np.expand_dims(
            img_array,
            axis=0
        )

        # Prediction
        prediction = model.predict(
            img_array,
            verbose=0
        )

        predicted_label = np.argmax(
            prediction[0]
        )

        predicted_class = class_names[
            predicted_label
        ]

        confidence = (
            np.max(prediction[0]) * 100
        )

        # Update totals
        total += 1
        class_total[folder_name] += 1

        if predicted_label == true_label:

            correct += 1
            class_correct[folder_name] += 1

            result = "CORRECT"

        else:

            result = "WRONG"

        # Print result
        print(
            f"{file_name} -> "
            f"{predicted_class} "
            f"({confidence:.2f}%) - "
            f"{result}"
        )

    # Class accuracy
    if class_total[folder_name] > 0:

        accuracy = (
            class_correct[folder_name]
            / class_total[folder_name]
            * 100
        )

        print(
            f"\n{folder_name.capitalize()} accuracy: "
            f"{class_correct[folder_name]}/"
            f"{class_total[folder_name]} "
            f"= {accuracy:.2f}%"
        )

# ============================================================
# FINAL RESULTS
# ============================================================

print("\n==========================================")
print("LUNG V3 EXTERNAL TEST RESULT")
print("==========================================")

if total > 0:

    overall_accuracy = (
        correct / total * 100
    )

    print(
        f"Total images tested: {total}"
    )

    print(
        f"Correct predictions: {correct}"
    )

    print(
        f"Wrong predictions: {total - correct}"
    )

    print(
        f"Overall accuracy: "
        f"{overall_accuracy:.2f}%"
    )

print("\n==========================================")
print("CLASS-WISE ACCURACY")
print("==========================================")

for class_name in classes:

    if class_total[class_name] > 0:

        accuracy = (
            class_correct[class_name]
            / class_total[class_name]
            * 100
        )

        print(
            f"{class_name.capitalize()}: "
            f"{class_correct[class_name]}/"
            f"{class_total[class_name]} "
            f"= {accuracy:.2f}%"
        )

print("\n==========================================")
print("LUNG V3 EXTERNAL TEST COMPLETED")
print("==========================================")