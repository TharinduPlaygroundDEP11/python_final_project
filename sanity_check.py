# sanity_check.py  (MobileNetV3)
import numpy as np, tensorflow as tf
from tensorflow.keras.applications.mobilenet_v3 import preprocess_input

MODEL_PATH = "models/posture_mnetv3.keras"   # <<< use .keras (not .h5)
model = tf.keras.models.load_model(MODEL_PATH, compile=False)

print("Loaded model OK. Input shape:", model.input_shape)
print("Output shape:", model.output_shape)

x = np.random.randint(0,255,(2,224,224,3),dtype=np.uint8).astype("float32")
x = preprocess_input(x)
y = model.predict(x, verbose=0)
print("Forward pass OK. y shape:", y.shape, "sum row[0]=", float(y[0].sum()))
