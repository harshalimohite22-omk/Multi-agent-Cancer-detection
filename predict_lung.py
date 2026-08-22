import tensorflow as tf
import numpy as np
from tensorflow.keras.preprocessing import image

# Load trained lung cancer model
model = tf.keras.models.load_model("models/lung_cancer_model.keras")

# Class names
class_names = {
    0: "Benign",
    1: "Malignant",
    2: "Normal"
}

# Ask for image path
image_path = input("Enter the path of the lung CT image: ")

# Load and prepare image
img = image.load_img(
    image_path,
    target_size=(224, 224)
)

img_array = image.img_to_array(img)
img_array = img_array / 255.0
img_array = np.expand_dims(img_array, axis=0)

# Make prediction
prediction = model.predict(img_array)

predicted_class = np.argmax(prediction[0])
confidence = prediction[0][predicted_class] * 100

print("\nPrediction Result")
print("-------------------------")
print("Predicted condition:", class_names[predicted_class])
print(f"Confidence: {confidence:.2f}%")