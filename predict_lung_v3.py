import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing import image

# ============================================================
# SETTINGS
# ============================================================

MODEL_PATH = "models/lung_cancer_model_v3_best.keras"

IMG_SIZE = 224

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
# GET IMAGE PATH
# ============================================================

image_path = input(
    "\nEnter the path of the lung CT image: "
).strip().strip('"')

# ============================================================
# LOAD IMAGE
# ============================================================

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

# ============================================================
# PREDICTION
# ============================================================

prediction = model.predict(
    img_array,
    verbose=0
)

predicted_label = np.argmax(prediction[0])

predicted_class = class_names[predicted_label]

confidence = np.max(prediction[0]) * 100

# ============================================================
# RESULT
# ============================================================

print("\n==========================================")
print("LUNG V3 PREDICTION RESULT")
print("==========================================")

print(
    f"Predicted condition: {predicted_class}"
)

print(
    f"Confidence: {confidence:.2f}%"
)

print("==========================================")