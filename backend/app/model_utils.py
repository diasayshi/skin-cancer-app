import numpy as np
from PIL import Image
import io
import tensorflow as tf

# Load the model (move the model file to /backend for simplicity)
# Or use a relative path: model = tf.keras.models.load_model('../model/skin_model.h5')
# For production, it's better to keep the model with the backend.
# Let's assume you copied 'skin_model.h5' into the '/backend' folder.
try:
    model = tf.keras.models.load_model('./skin_model.h5')
except IOError:
    print("Error: Model file 'skin_model.h5' not found.")
    model = None

def preprocess_image(image_bytes: bytes) -> np.ndarray:
    image = Image.open(io.BytesIO(image_bytes))

    # Convert to RGB if it's not
    if image.mode != "RGB":
        image = image.convert("RGB")

    # Resize to model's expected input
    image = image.resize((224, 224))

    # Convert to numpy array and normalize
    image_array = np.array(image)
    image_array = image_array / 255.0  # Normalize to [0, 1]

    # Expand dimensions to create a batch of 1
    return np.expand_dims(image_array, axis=0)

def run_prediction(image_array: np.ndarray) -> tuple[str, float]:
    if model is None:
        raise RuntimeError("Model is not loaded.")

    prediction = model.predict(image_array)

    # The output is a single value between 0 and 1
    confidence_malignant = prediction[0][0]

    if confidence_malignant > 0.5:
        pred_class = "Malignant"
        confidence_percent = confidence_malignant * 100
    else:
        pred_class = "Benign"
        confidence_percent = (1 - confidence_malignant) * 100

    return pred_class, confidence_percent