import io
import json
import os
from collections import Counter
from typing import Optional

os.environ["TF_USE_LEGACY_KERAS"] = "1"

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
import numpy as np
from PIL import Image, ImageEnhance, ImageOps
import tensorflow as tf

app = FastAPI(title="API de Detección de Cáncer Oral")

# Control estricto de CORS según Capítulo 2 (configurable vía variable de entorno ALLOWED_ORIGINS)
ALLOWED_ORIGINS = [
    origin.strip()
    for origin in os.getenv(
        "ALLOWED_ORIGINS",
        "https://cancerapp.vercel.app,http://localhost:5173",
    ).split(",")
    if origin.strip()
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["POST", "OPTIONS"],
    allow_headers=["Authorization", "Content-Type"],
)

model = None
clases: list[str] = []
UMBRAL_DECISION = 0.40  # Ajustable dentro de [0.35, 0.45] según calibración ROC


@app.on_event("startup")
async def load_model() -> None:
    global model, clases
    try:
        model = tf.keras.models.load_model("Oral_cancer_detection_v2.h5")
        with open("clases.json", "r", encoding="utf-8") as f:
            clases = json.load(f)
        print("✅ Modelo y clases cargados correctamente en memoria.")
    except Exception as e:
        print(f"❌ Error al cargar el modelo o las clases: {e}")


def generar_variantes_en_memoria(base_img: Image.Image, n_passes: int) -> list[np.ndarray]:
    """Genera n_passes tensores 256x256 normalizados en [0, 1] en RAM sin persistir."""
    variantes: list[Image.Image] = [base_img.resize((256, 256))]

    if n_passes > 1:
        variantes.append(ImageOps.mirror(base_img).resize((256, 256)))
    if n_passes > 2:
        variantes.append(ImageEnhance.Brightness(base_img).enhance(1.05).resize((256, 256)))
    if n_passes > 3:
        variantes.append(ImageEnhance.Brightness(base_img).enhance(0.95).resize((256, 256)))
    if n_passes > 4:
        variantes.append(
            ImageOps.mirror(ImageEnhance.Contrast(base_img).enhance(1.05)).resize((256, 256))
        )

    tensores: list[np.ndarray] = []
    for i in range(n_passes):
        img_var = variantes[i % len(variantes)]
        base_array = np.asarray(img_var, dtype=np.float32) / 255.0
        tensores.append(np.expand_dims(base_array, axis=0))
    return tensores


@app.post("/predict")
async def predict_image(
    file: UploadFile = File(...),
    lesion_duration: Optional[str] = Form(default=None),
    lesion_notes: Optional[str] = Form(default=None),
    num_passes: int = Form(default=5),
) -> dict:
    if model is None or not clases:
        raise HTTPException(
            status_code=503,
            detail="El modelo no está cargado en memoria.",
        )

    try:
        n_passes = max(1, min(num_passes, 10))
        contents = await file.read()
        base_image = Image.open(io.BytesIO(contents)).convert("RGB")

        tensores = generar_variantes_en_memoria(base_image, n_passes)

        votos_clase: list[str] = []
        probabilidades_por_clase: dict[str, list[float]] = {c: [] for c in clases}

        for tensor in tensores:
            pred = model.predict(tensor, verbose=0)
            prob_positiva = float(pred[0][0])
            idx_clase = int(prob_positiva > UMBRAL_DECISION)
            clase_predicha = clases[idx_clase]

            votos_clase.append(clase_predicha)
            conf_pasada = prob_positiva if idx_clase == 1 else (1.0 - prob_positiva)
            probabilidades_por_clase[clase_predicha].append(conf_pasada)

        conteo_votos = Counter(votos_clase)
        diagnostico_ganador, votos_ganador = conteo_votos.most_common(1)[0]

        confs_ganador = probabilidades_por_clase.get(diagnostico_ganador, [])
        confianza_promedio = float(np.mean(confs_ganador)) if confs_ganador else 0.0

        return {
            "filename": file.filename,
            "prediction": diagnostico_ganador,
            "confidence_score": confianza_promedio,
            "consensus_votes": f"{votos_ganador}/{n_passes}",
            "lesion_duration": lesion_duration,
            "lesion_notes": lesion_notes,
        }

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Error al procesar la imagen: {e}")