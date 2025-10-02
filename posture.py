import os
import cv2
import numpy as np
import tensorflow as tf

# Load model once at startup
MODEL_PATH = os.path.join("models", "posture_model_v1.h5")
model = tf.keras.models.load_model(MODEL_PATH)

# Define class names (must match training order)
CLASS_NAMES = ["Arm_Raise", "Knee_Extension", "Squats"]

IMG_SIZE = (224, 224)

def preprocess_frame(frame):
    img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, IMG_SIZE)
    img = img.astype(np.float32)
    img = tf.keras.applications.efficientnet.preprocess_input(img)
    return np.expand_dims(img, axis=0)

def predict_video(video_path, save_path=None):
    cap = cv2.VideoCapture(video_path)
    predictions = []

    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    out = None
    if save_path:
        out = cv2.VideoWriter(save_path, fourcc, fps, (w, h))

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        inp = preprocess_frame(frame)
        probs = model.predict(inp, verbose=0)[0]
        pred_idx = int(np.argmax(probs))
        label = CLASS_NAMES[pred_idx]
        conf = probs[pred_idx]

        predictions.append({"class": label, "confidence": float(conf)})

        if out:
            cv2.putText(frame, f"{label} ({conf:.2f})", (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)
            out.write(frame)

    cap.release()
    if out:
        out.release()

    return predictions
