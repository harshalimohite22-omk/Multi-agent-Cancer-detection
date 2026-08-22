import tensorflow as tf
from tensorflow.keras.preprocessing import image
import numpy as np
import os

# Load the best V2 model
model_path = "models/lung_cancer_model_v2_best.keras"
model = tf.keras.models.load_model(model_path)

# Class names
class_names = {
    0: "Benign",
    1: "Malignant",
    2: "Normal"
}

# Ask user for image path
image_path = input("Enter the path of the lung CT image: ").strip()

# Check if file exists
if not os.path.exists(image_path):
    print("Error: Image file not found.")
    exit()

# Load image
img = image.load_img(
    image_path,
    target_size=(224, 224)
)

# Convert image to array
img_array = image.img_to_array(img)

# Rescale
img_array = img_array / 255.0

# Add batch dimension
img_array = np.expand_dims(img_array, axis=0)

# Prediction
predictions = model.predict(img_array, verbose=0)

# Get predicted class
predicted_class = np.argmax(predictions[0])

# Get confidence
confidence = predictions[0][predicted_class] * 100

print("\nPrediction Result")
print("-------------------------")
print("Predicted condition:", class_names[predicted_class])
print(f"Confidence: {confidence:.2f}%")
