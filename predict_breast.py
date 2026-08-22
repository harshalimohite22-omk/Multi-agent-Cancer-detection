import tensorflow as tf
import numpy as np
from PIL import Image

# Load trained breast model
model = tf.keras.models.load_model(
    "models/breast_cancer_model.keras"
)

# Class names
class_names = {
    0: "Benign",
    1: "Malignant",
    2: "Normal"
}

# Ask for image path
image_path = input("Enter the path of the breast ultrasound image: ")

# Load image
image = Image.open(image_path).convert("RGB")

# Resize image
image = image.resize((224, 224))

# Convert to array
image_array = np.array(image) / 255.0

# Add batch dimension
image_array = np.expand_dims(image_array, axis=0)

# Prediction
prediction = model.predict(image_array)

predicted_class = np.argmax(prediction[0])
confidence = prediction[0][predicted_class] * 100

print("\nPrediction Result")
print("-------------------------")
print("Predicted condition:", class_names[predicted_class])
print(f"Confidence: {confidence:.2f}%")