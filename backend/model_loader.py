import os
import tensorflow as tf

# ============================================================
# MODEL PATHS
# ============================================================

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MODELS_DIR = os.path.join(BASE_DIR, "models")

MODEL_PATHS = {
    "blood": os.path.join(
        MODELS_DIR,
        "blood_cancer_model_v2_best.keras"
    ),

    "lung": os.path.join(
        MODELS_DIR,
        "lung_cancer_model_v3_best.keras"
    ),

    "breast": os.path.join(
        MODELS_DIR,
        "breast_cancer_model.keras"
    ),

    "skin": os.path.join(
        MODELS_DIR,
        "skin_cancer_model.keras"
    )
}

# ============================================================
# LOAD MODELS
# ============================================================

models = {}

print("==========================================")
print("LOADING CANCER MODELS")
print("==========================================")

for cancer_type, model_path in MODEL_PATHS.items():

    print(f"\nLoading {cancer_type} model...")

    if not os.path.exists(model_path):
        print(f"WARNING: Model not found: {model_path}")
        continue

    try:
        models[cancer_type] = tf.keras.models.load_model(model_path)

        print(f"{cancer_type.upper()} MODEL LOADED SUCCESSFULLY")
        print(f"Path: {model_path}")
        print(f"Output shape: {models[cancer_type].output_shape}")

    except Exception as e:
        print(f"ERROR loading {cancer_type} model:")
        print(e)

print("\n==========================================")
print("MODEL LOADING COMPLETE")
print("==========================================")

print("\nAvailable models:")

for cancer_type in models:
    print(f"✓ {cancer_type}")

print("==========================================")