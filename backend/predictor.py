import numpy as np
import tensorflow as tf
from PIL import Image


# ============================================================
# SETTINGS
# ============================================================

IMG_SIZE = 224


# ============================================================
# CLASS NAMES
# ============================================================

CLASS_NAMES = {

    "blood": [
        "Leukemia",
        "Normal"
    ],

    "lung": [
        "Lung Cancer",
        "Normal"
    ],

    "breast": [
        "Malignant",
        "Benign"
    ],

    "skin": [
        "Malignant",
        "Benign"
    ]
}


# ============================================================
# IMAGE PREPROCESSING
# ============================================================

def preprocess_image(image):

    image = image.convert("RGB")

    image = image.resize(
        (IMG_SIZE, IMG_SIZE)
    )

    image = np.array(image)

    image = image.astype("float32") / 255.0

    image = np.expand_dims(
        image,
        axis=0
    )

    return image


# ============================================================
# PREDICTION
# ============================================================

def predict_cancer(
    model,
    cancer_type,
    image
):

    # Preprocess image
    processed_image = preprocess_image(image)

    # Model prediction
    predictions = model.predict(
        processed_image,
        verbose=0
    )

    probabilities = predictions[0]

    # Find highest probability
    predicted_index = int(
        np.argmax(probabilities)
    )

    confidence = float(
        probabilities[predicted_index] * 100
    )

    # Get class name
    class_names = CLASS_NAMES.get(
        cancer_type,
        []
    )

    if predicted_index < len(class_names):

        predicted_class = class_names[
            predicted_index
        ]

    else:

        predicted_class = str(
            predicted_index
        )

    return {

        "cancer_type": cancer_type,

        "prediction": predicted_class,

        "confidence": round(
            confidence,
            2
        ),

        "probabilities": [
            round(
                float(probability) * 100,
                2
            )

            for probability in probabilities
        ]
    }