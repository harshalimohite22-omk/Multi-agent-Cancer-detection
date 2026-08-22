import os
import numpy as np
import tensorflow as tf

from flask import Flask, request, jsonify
from flask_cors import CORS
from PIL import Image

# ============================================================
# CONFIGURATION
# ============================================================

IMG_SIZE = 224

MODEL_PATH = os.path.join(
    "models",
    "blood_cancer_model_v2_best.keras"
)

# ============================================================
# FLASK APP
# ============================================================

app = Flask(__name__)
CORS(app)

# ============================================================
# LOAD MODEL
# ============================================================

print("==========================================")
print("LOADING BLOOD CANCER MODEL")
print("==========================================")

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(
        f"Model not found: {MODEL_PATH}"
    )

model = tf.keras.models.load_model(MODEL_PATH)

print("Model loaded successfully!")
print("Model output shape:", model.output_shape)

# ============================================================
# HOME ROUTE
# ============================================================

@app.route("/", methods=["GET"])
def home():

    return jsonify({
        "status": "online",
        "message": "Multi-Cancer Detection API is running",
        "model": "Blood Cancer V2"
    })


# ============================================================
# HEALTH CHECK
# ============================================================

@app.route("/health", methods=["GET"])
def health():

    return jsonify({
        "status": "healthy",
        "model_loaded": True
    })


# ============================================================
# BLOOD CANCER PREDICTION
# ============================================================

@app.route("/predict/blood", methods=["POST"])
def predict_blood():

    try:

        if "image" not in request.files:

            return jsonify({
                "success": False,
                "error": "No image uploaded"
            }), 400

        file = request.files["image"]

        if file.filename == "":
            return jsonify({
                "success": False,
                "error": "No image selected"
            }), 400

        # ----------------------------------------------------
        # LOAD IMAGE
        # ----------------------------------------------------

        image = Image.open(file).convert("RGB")

        image = image.resize(
            (IMG_SIZE, IMG_SIZE)
        )

        image_array = np.array(image).astype(
            "float32"
        ) / 255.0

        image_array = np.expand_dims(
            image_array,
            axis=0
        )

        # ----------------------------------------------------
        # MODEL PREDICTION
        # ----------------------------------------------------

        prediction = model.predict(
            image_array,
            verbose=0
        )[0]

        # Model mapping:
        # 0 = leukemia
        # 1 = normal

        leukemia_probability = float(
            prediction[0]
        )

        normal_probability = float(
            prediction[1]
        )

        if leukemia_probability > normal_probability:

            result = "Leukemia"

            confidence = leukemia_probability

        else:

            result = "Normal"

            confidence = normal_probability

        # ----------------------------------------------------
        # RESPONSE
        # ----------------------------------------------------

        return jsonify({

            "success": True,

            "prediction": result,

            "confidence": round(
                confidence * 100,
                2
            ),

            "probabilities": {

                "leukemia": round(
                    leukemia_probability * 100,
                    2
                ),

                "normal": round(
                    normal_probability * 100,
                    2
                )

            },

            "message":
                "Prediction generated successfully."
        })

    except Exception as e:

        print("Prediction error:", str(e))

        return jsonify({

            "success": False,

            "error": str(e)

        }), 500


# ============================================================
# START SERVER
# ============================================================

if __name__ == "__main__":

    print("")
    print("==========================================")
    print("MULTI-CANCER DETECTION BACKEND")
    print("==========================================")

    print("Starting Flask server...")
    print("Local: http://127.0.0.1:5000")
    print("Network: http://0.0.0.0:5000")

    app.run(
        host="0.0.0.0",
        port=5000,
        debug=True
    )