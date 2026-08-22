import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing import image

# ============================================================
# SETTINGS
# ============================================================

MODEL_PATH = "models/lung_cancer_model_v2_best.keras"
TEST_PATH = "dataset/lung/lung_test"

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

print("\nLoading Lung V2 model...")

model = tf.keras.models.load_model(MODEL_PATH)

print("Model loaded successfully!")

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
print("EXTERNAL LUNG DATASET DETAILED TEST")
print("==========================================")

for folder_name, true_label in classes.items():

    folder_path = os.path.join(TEST_PATH, folder_name)

    print("\n")
    print("==========================================")
    print(f"ACTUAL CLASS: {folder_name.upper()}")
    print("==========================================")

    files = [
        f for f in os.listdir(folder_path)
        if f.lower().endswith((".jpg", ".jpeg", ".png"))
    ]

    files.sort()

    for file_name in files:

        image_path = os.path.join(folder_path, file_name)

        # ----------------------------------------------------
        # LOAD IMAGE
        # ----------------------------------------------------

        img = image.load_img(
            image_path,
            target_size=(IMG_SIZE, IMG_SIZE)
        )

        img_array = image.img_to_array(img)

        img_array = img_array / 255.0

        img_array = np.expand_dims(img_array, axis=0)

        # ----------------------------------------------------
        # PREDICTION
        # ----------------------------------------------------

        prediction = model.predict(
            img_array,
            verbose=0
        )

        predicted_label = np.argmax(prediction[0])

        confidence = np.max(prediction[0]) * 100

        predicted_class = class_names[predicted_label]

        # ----------------------------------------------------
        # CHECK RESULT
        # ----------------------------------------------------

        total += 1
        class_total[folder_name] += 1

        if predicted_label == true_label:

            correct += 1
            class_correct[folder_name] += 1

            result = "CORRECT"

        else:

            result = "WRONG"

        # ----------------------------------------------------
        # PRINT DETAILED RESULT
        # ----------------------------------------------------

        print(f"\nImage: {file_name}")
        print(f"Actual: {class_names[true_label]}")
        print(f"Predicted: {predicted_class}")
        print(f"Confidence: {confidence:.2f}%")
        print(f"Result: {result}")

    # --------------------------------------------------------
    # CLASS ACCURACY
    # --------------------------------------------------------

    class_accuracy = (
        class_correct[folder_name]
        / class_total[folder_name]
        * 100
    )

    print("------------------------------------------")
    print(
        f"{folder_name.capitalize()} accuracy: "
        f"{class_correct[folder_name]}/"
        f"{class_total[folder_name]} "
        f"= {class_accuracy:.2f}%"
    )

# ============================================================
# FINAL RESULTS
# ============================================================

overall_accuracy = correct / total * 100

print("\n")
print("==========================================")
print("FINAL EXTERNAL TEST RESULT")
print("==========================================")

print(f"Total images tested: {total}")
print(f"Correct predictions: {correct}")
print(f"Wrong predictions: {total - correct}")
print(f"Overall accuracy: {overall_accuracy:.2f}%")

print("\n==========================================")
print("CLASS-WISE ACCURACY")
print("==========================================")

for class_name in classes:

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
print("EXTERNAL TEST COMPLETED")
print("==========================================")