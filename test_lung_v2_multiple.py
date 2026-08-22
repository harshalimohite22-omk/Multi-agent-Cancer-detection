import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing import image

# -----------------------------
# Model
# -----------------------------
MODEL_PATH = "models/lung_cancer_model_v2_best.keras"

model = tf.keras.models.load_model(MODEL_PATH)

IMG_SIZE = 224

class_names = ["Benign", "Malignant", "Normal"]

# -----------------------------
# Dataset folders
# -----------------------------
folders = {
    "Benign": "dataset/lung/IQOTH_NCCD/Bengin cases",
    "Malignant": "dataset/lung/IQOTH_NCCD/Malignant cases",
    "Normal": "dataset/lung/IQOTH_NCCD/Normal cases"
}

# Number of images to test from each class
NUM_IMAGES = 10

print("\n==========================================")
print("LUNG V2 MULTIPLE IMAGE TEST")
print("==========================================")

for actual_class, folder_path in folders.items():

    files = [
        f for f in os.listdir(folder_path)
        if f.lower().endswith((".jpg", ".jpeg", ".png"))
    ]

    # Take first 10 images
    files = files[:NUM_IMAGES]

    correct = 0

    print(f"\n\nActual class: {actual_class}")
    print("------------------------------------------")

    for file_name in files:

        image_path = os.path.join(folder_path, file_name)

        img = image.load_img(
            image_path,
            target_size=(IMG_SIZE, IMG_SIZE)
        )

        img_array = image.img_to_array(img)
        img_array = img_array / 255.0
        img_array = np.expand_dims(img_array, axis=0)

        prediction = model.predict(img_array, verbose=0)

        predicted_index = np.argmax(prediction[0])
        predicted_class = class_names[predicted_index]

        confidence = prediction[0][predicted_index] * 100

        if predicted_class == actual_class:
            correct += 1
            result = "CORRECT"
        else:
            result = "WRONG"

        print(
            f"{file_name} -> "
            f"{predicted_class} "
            f"({confidence:.2f}%) - {result}"
        )

    accuracy = (correct / len(files)) * 100

    print("------------------------------------------")
    print(
        f"{actual_class} accuracy: "
        f"{correct}/{len(files)} = {accuracy:.2f}%"
    )

print("\n==========================================")
print("TEST COMPLETED")
print("==========================================")