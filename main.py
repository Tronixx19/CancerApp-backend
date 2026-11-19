import os
os.environ["TF_USE_LEGACY_KERAS"] = "1"

from fastapi import FastAPI, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
import tensorflow as tf
import numpy as np
from PIL import Image
import io
import json
from typing import Optional

app = FastAPI(title="API de Detección de Cáncer Oral")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

model = None
clases = []

@app.on_event("startup")
async def load_model():
    global model, clases
    try:
        model = tf.keras.models.load_model("Oral_cancer_detection_v2.h5")
        with open("clases.json", "r") as f:
            clases = json.load(f)
        print("✅ Modelo DenseNet y clases cargados correctamente en memoria.")
    except Exception as e:
        print(f"❌ Error al cargar el modelo o las clases: {e}")

@app.post("/predict")
async def predict_image(
    file: UploadFile = File(...),
    lesion_duration: Optional[str] = Form(default=None),
    lesion_notes: Optional[str] = Form(default=None),
):
    try:
        contents = await file.read()
        image = Image.open(io.BytesIO(contents)).convert("RGB")

        image = image.resize((256, 256))
        img_array = np.array(image) / 255.0
        img_array = np.expand_dims(img_array, axis=0)

        prediction = model.predict(img_array)
        confidence = float(prediction[0][0])

        predicted_class = clases[int(confidence > 0.5)]

        return {
            "filename": file.filename,
            "prediction": predicted_class,
            "confidence_score": confidence,
            "lesion_duration": lesion_duration,
            "lesion_notes": lesion_notes,
        }

    except Exception as e:
        return {"error": str(e)}