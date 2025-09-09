import os
import base64
import numpy as np
import cv2
import tensorflow as tf
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from tensorflow.keras.models import load_model

# ----------------------
# CONFIG
# ----------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "models", "emotune_final.keras")

# Load model once
try:
    model = load_model(MODEL_PATH)
    model = tf.function(model)  # Compile graph for faster repeated inference
    print("Model loaded successfully")
except Exception as e:
    print("Error loading model:", e)
    raise e

# Emotion classes (ensure these match your trained model)
EMOTIONS = ["angry", "disgust", "fear", "happy", "sad", "surprise", "neutral"]

# Predefined song recommendations per emotion
SONG_LIBRARY = {
    "angry": ["Angry Song 1", "Angry Song 2", "Angry Song 3", "Angry Song 4", "Angry Song 5"],
    "disgust": ["Disgust Song 1", "Disgust Song 2", "Disgust Song 3", "Disgust Song 4", "Disgust Song 5"],
    "fear": ["Fear Song 1", "Fear Song 2", "Fear Song 3", "Fear Song 4", "Fear Song 5"],
    "happy": ["Happy Song 1", "Happy Song 2", "Happy Song 3", "Happy Song 4", "Happy Song 5"],
    "sad": ["Sad Song 1", "Sad Song 2", "Sad Song 3", "Sad Song 4", "Sad Song 5"],
    "surprise": ["Surprise Song 1", "Surprise Song 2", "Surprise Song 3", "Surprise Song 4", "Surprise Song 5"],
    "neutral": ["Neutral Song 1", "Neutral Song 2", "Neutral Song 3", "Neutral Song 4", "Neutral Song 5"]
}

# ----------------------
# FastAPI App Setup
# ----------------------
app = FastAPI(title="EmoTune API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ----------------------
# Pydantic Models
# ----------------------
class ImageRequest(BaseModel):
    image_base64: str

class Prediction(BaseModel):
    label: str
    confidence: float
    songs: list[str]
    message: str = ""

# ----------------------
# Helper Functions
# ----------------------
def preprocess_image(b64: str):
    """Convert base64 string to model input"""
    if not b64:
        raise ValueError("No image data provided")

    try:
        data = base64.b64decode(b64.split(",")[-1])
        np_arr = np.frombuffer(data, np.uint8)
        img = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

        if img is None:
            raise ValueError("Could not decode image")

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        face = cv2.resize(gray, (48, 48)) / 255.0
        face = np.expand_dims(face, axis=(0, -1))  # Shape: (1,48,48,1)

        return face
    except Exception as e:
        raise ValueError("Image preprocessing failed: " + str(e))

# ----------------------
# Routes
# ----------------------
@app.post("/predict", response_model=Prediction)
def predict(req: ImageRequest):
    try:
        face = preprocess_image(req.image_base64)
        preds = model(face)[0].numpy()
        idx = int(np.argmax(preds))
        emotion = EMOTIONS[idx]
        confidence = float(preds[idx])
        songs = SONG_LIBRARY.get(emotion, ["No songs found"])

        return {"label": emotion, "confidence": confidence, "songs": songs, "message": "ok"}

    except Exception as e:
        print("Prediction error:", str(e))
        return {"label": "error", "confidence": 0.0, "songs": [], "message": str(e)}
