"""Serviço de inferência do EcoTriagem. Segue o CONTRATO_INFERENCIA.md."""

import io
import os

from dotenv import load_dotenv
from fastapi import FastAPI, UploadFile
from PIL import Image
from ultralytics import YOLO

load_dotenv()

CAMINHO_MODELO = os.getenv("MODELO_PATH", r"D:\projeto\eco-triagem\runs\garrafa_v2\weights\best.pt")
CONF_MINIMA = float(os.getenv("CONF_MINIMA", "0.6"))
MODEL_VERSION = os.getenv("MODEL_VERSION", "yolo26n-garrafa-v2")

CLASSE_PARA_MATERIAL = {
    "plastico_pet_transparente": "plastico",
    "plastico_pead_colorido": "plastico",
    "plastico_ps": "plastico",
    "papel_papelao": "papel",
    "papel_outro": "papel",
    "metal_lata_aluminio": "metal",
    "metal_lata_aco": "metal",
    "metal_aluminio_outro": "metal",
    "metal_outro": "metal",
    "vidro_incolor": "vidro",
    "vidro_ambar": "vidro",
    "vidro_verde": "vidro",
    "vidro_outros": "vidro",
    "organico": "organico",
}

TITULO = {
    "plastico_pet_transparente": "Garrafa PET",
    "plastico_pead_colorido": "Plástico PEAD",
    "papel_papelao": "Papelão",
    "metal_lata_aluminio": "Lata de alumínio",
    "metal_lata_aco": "Lata de aço",
    "vidro_incolor": "Vidro incolor",
    "vidro_ambar": "Vidro âmbar",
    "vidro_verde": "Vidro verde",
    "organico": "Orgânico",
}

app = FastAPI(title="EcoTriagem — inferência", version="1.0.0")
detector = YOLO(CAMINHO_MODELO)


@app.get("/")
def status():
    return {
        "servico": "inferencia",
        "classes": list(detector.names.values()),
        "model_version": MODEL_VERSION,
        "conf_minima": CONF_MINIMA,
    }


@app.post("/predict")
async def predict(file: UploadFile):
    imagem = Image.open(io.BytesIO(await file.read())).convert("RGB")
    resultado = detector.predict(imagem, conf=CONF_MINIMA, verbose=False)[0]

    if resultado.boxes is None or len(resultado.boxes) == 0:
        return {
            "material": "outros",
            "title": "Não identificado",
            "confidence": 0.0,
            "quality": None,
            "model_version": MODEL_VERSION,
        }

    melhor = resultado.boxes[int(resultado.boxes.conf.argmax())]
    classe = detector.names[int(melhor.cls)]
    confianca = float(melhor.conf)

    return {
        "material": CLASSE_PARA_MATERIAL.get(classe, "outros"),
        "title": TITULO.get(classe, classe),
        "confidence": confianca,
        "quality": None,
        "model_version": MODEL_VERSION,
    }