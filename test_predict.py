from fastapi import FastAPI, Request
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import numpy as np
import base64
import io
from PIL import Image

app = FastAPI()

# Load your trained model
model = load_model("your_model.h5")

@app.post("/predict")
async def predict(request: Request):
    try:
        data = await request.json()
        img_base64 = data["image_base64"].split(",")[1]

        # Decode base64 to bytes
        img_bytes = base64.b64decode(img_base64)
        img = Image.open(io.BytesIO(img_bytes)).convert("RGB")  # Ensure 3 channels
        img = img.resize((224, 224))  # Resize to model input size

        # Convert to numpy array and scale if needed
        img_array = np.array(img) / 255.0  # Scale if your model expects 0-1
        img_array = np.expand_dims(img_array, axis=0)  # Add batch dimension

        # Predict
        preds = model.predict(img_array)
        label = np.argmax(preds, axis=1)[0]
        confidence = float(np.max(preds))

        return {"label": str(label), "confidence": confidence, "songs": []}

    except Exception as e:
        return {"label": "error", "confidence": 0.0, "songs": [], "message": str(e)}
