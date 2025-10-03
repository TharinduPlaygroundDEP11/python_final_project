import os
import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.applications.mobilenet_v3 import preprocess_input  # ✅ match training

# -----------------------------
# Model + classes
# -----------------------------
# Put your trained file here (.keras or .h5 created by your training notebook)
MODEL_PATH = os.path.join("models", "posture_mnetv3.keras")   # or posture_mnetv3.keras

# Must match training order exactly
CLASS_NAMES = ["Arm_Raise", "Knee_Extension", "Squats"]

# Input size used for training
IMG_SIZE = (224, 224)

# -----------------------------
# Load model once at import
# -----------------------------
model = tf.keras.models.load_model(MODEL_PATH, compile=False)
try:
    print("Loaded model:", MODEL_PATH)
    print("Input shape:", model.input_shape, "| Output shape:", model.output_shape)
except Exception:
    pass

# -----------------------------
# Utilities
# -----------------------------
def _load_rgb(path):
    img = cv2.imread(path)
    if img is None:
        raise ValueError(f"Failed to read image: {path}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

def _preprocess_image(img_rgb):
    img = cv2.resize(img_rgb, IMG_SIZE, interpolation=cv2.INTER_AREA)
    x = img.astype(np.float32)
    x = preprocess_input(x)      # ✅ MobileNetV3 preprocessing
    x = np.expand_dims(x, axis=0)
    return x

# -----------------------------
# Public: predict on single image path
# -----------------------------
def predict_image(image_path: str):
    """
    Returns: {"pred_class": str, "probs": {class_name: prob, ...}}
    """
    img_rgb = _load_rgb(image_path)
    x = _preprocess_image(img_rgb)
    probs = model.predict(x, verbose=0)[0]  # (C,)
    pred_idx = int(np.argmax(probs))
    return {
        "pred_class": CLASS_NAMES[pred_idx],
        "probs": {CLASS_NAMES[i]: float(probs[i]) for i in range(len(CLASS_NAMES))}
    }
