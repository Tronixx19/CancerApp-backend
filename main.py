import os
os.environ["TF_USE_LEGACY_KERAS"] = "1" 

from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
import tensorflow as tf
import numpy as np
from PIL import Image
import io
import json

# ... (el resto del código sigue igual) ...

# Inicializamos la aplicación
app = FastAPI(title="API de Detección de Cáncer Oral")

# Configurar CORS para permitir que tu frontend web se comunique con esta API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], # En producción, cambia el "*" por la URL exacta de tu frontend
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Variables globales para el modelo y las clases
model = None
clases = []

# Cargar el modelo al iniciar el servidor para no tener latencia en cada petición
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
async def predict_image(file: UploadFile = File(...)):
    try:
        # Leer los bytes del archivo subido
        contents = await file.read()
        
        # Convertir a imagen y asegurar que esté en RGB
        image = Image.open(io.BytesIO(contents)).convert("RGB")
        
        # Preprocesamiento: Ajustar tamaño a 224x224 (estándar de DenseNet) y normalizar
        image = image.resize((256, 256))
        img_array = np.array(image) / 255.0
        img_array = np.expand_dims(img_array, axis=0)
        
        # Realizar la predicción
        prediction = model.predict(img_array)
        confidence = float(prediction[0][0])
        
        # Determinar la clase (ajusta la lógica si tu modelo es multicategórico o sigmoide)
        predicted_class = clases[int(confidence > 0.5)] 
        
        return {
            "filename": file.filename,
            "prediction": predicted_class,
            "confidence_score": confidence
        }
        
    except Exception as e:
        return {"error": str(e)}