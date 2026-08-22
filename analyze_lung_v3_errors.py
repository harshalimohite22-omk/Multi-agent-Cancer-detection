import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing import image

# ============================================================
# SETTINGS
# ============================================================

MODEL_PATH = "models/lung_cancer_model_v3_best.keras"

TEST_PATH = "dataset/lung/external_train/malignant"

IMG_SIZE = 224

class_names = [
    "Benign",
    "Malignant",
    "Normal"
]

# ============================================================
# LOAD MODEL
# ============================================================

print("\n==========================================")
print("LUNG V3 MALIGNANT ERROR ANALYSIS")
print("==========================================")

print("\nLoading Lung V3 model...")

model = tf.keras.models.load_model(MODEL_PATH)

print("Lung V3 model loaded successfully!")

# ============================================================
# GET MALIGNANT IMAGES
# ============================================================

files = [
    f for f in os.listdir(TEST_PATH)
    if f.lower().endswith((".jpg", ".jpeg", ".png"))
]

files.sort()

print(f"\nMalignant images found: {len(files)}")

print("\n==========================================")
print("PREDICTION DETAILS")
print("==========================================")

# ============================================================
# ANALYZE EACH IMAGE
# ============================================================

for file_name in files:

    image_path = os.path.join(
        TEST_PATH,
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
    )[0]

    predicted_label = np.argmax(prediction)

    predicted_class = class_names[
        predicted_label
    ]

    print("\n------------------------------------------")
    print("Image:", file_name)
    print("Actual: Malignant")
    print("Predicted:", predicted_class)

    print(
        f"Benign probability: "
        f"{prediction[0] * 100:.2f}%"
    )

    print(
        f"Malignant probability: "
        f"{prediction[1] * 100:.2f}%"
    )

    print(
        f"Normal probability: "
        f"{prediction[2] * 100:.2f}%"
    )

    print(
        f"Confidence: "
        f"{np.max(prediction) * 100:.2f}%"
    )

print("\n==========================================")
print("ERROR ANALYSIS COMPLETED")
print("==========================================")