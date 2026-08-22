import tensorflow as tf
import numpy as np
from PIL import Image

# Load trained model
model = tf.keras.models.load_model("models/skin_cancer_model.keras")

# Class labels
class_names = {
    0: "Actinic Keratosis",
    1: "Basal Cell Carcinoma",
    2: "Benign Keratosis",
    3: "Dermatofibroma",
    4: "Melanoma",
    5: "Melanocytic Nevi",
    6: "Vascular Lesion"
}

# Image path
image_path = input("Enter the path of the skin image: ")

# Open and prepare image
image = Image.open(image_path).convert("RGB")
image = image.resize((224, 224))

# Convert image to array
image_array = np.array(image) / 255.0
image_array = np.expand_dims(image_array, axis=0)

# Make prediction
prediction = model.predict(image_array)

predicted_class = np.argmax(prediction[0])
confidence = prediction[0][predicted_class] * 100

print("\nPrediction Result")
print("-------------------------")
print("Predicted condition:", class_names[predicted_class])
print("Confidence:", round(confidence, 2), "%")