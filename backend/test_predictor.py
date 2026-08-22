from PIL import Image

from model_loader import models
from predictor import predict_cancer


# ============================================================
# TEST IMAGE
# ============================================================

IMAGE_PATH = "test_image.jpg"

CANCER_TYPE = "blood"


# ============================================================
# CHECK MODEL
# ============================================================

if CANCER_TYPE not in models:

    print("ERROR: Model not loaded.")

    print("Available models:")
    print(list(models.keys()))

    exit()


# ============================================================
# LOAD IMAGE
# ============================================================

try:

    image = Image.open(IMAGE_PATH)

    print("Image loaded successfully!")

except Exception as e:

    print("ERROR loading image:")
    print(e)

    exit()


# ============================================================
# PREDICT
# ============================================================

result = predict_cancer(
    models[CANCER_TYPE],
    CANCER_TYPE,
    image
)


# ============================================================
# RESULT
# ============================================================

print("\n==========================================")
print("PREDICTION RESULT")
print("==========================================")

print("Cancer type:", result["cancer_type"])
print("Prediction:", result["prediction"])
print("Confidence:", result["confidence"], "%")

print("Probabilities:", result["probabilities"])

print("==========================================")