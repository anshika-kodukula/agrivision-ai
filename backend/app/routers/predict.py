import io
import os
import uuid

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile
from PIL import Image, UnidentifiedImageError
from sqlalchemy.orm import Session

from app.database import get_db
from app.deps import get_current_user
from app import models, schemas
from app.ml.model_loader import predict_image, ModelNotLoadedError, is_ready, get_load_error
from app.ml.disease_info import get_disease_info
from app.config import settings

router = APIRouter(prefix="/api", tags=["predict"])

UPLOAD_DIR = "uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)

ALLOWED_CONTENT_TYPES = {"image/jpeg", "image/png", "image/webp", "image/jpg"}
MAX_FILE_SIZE_MB = 8


@router.get("/health")
def health():
    return {"status": "ok", "model_ready": is_ready(), "model_error": get_load_error()}


@router.post("/predict")
async def predict(
    file: UploadFile

):
    if file.content_type not in ALLOWED_CONTENT_TYPES:
        raise HTTPException(status_code=400, detail="Please upload a JPEG, PNG, or WEBP image.")

    raw_bytes = await file.read()
    if len(raw_bytes) > MAX_FILE_SIZE_MB * 1024 * 1024:
        raise HTTPException(status_code=400, detail=f"Image exceeds {MAX_FILE_SIZE_MB}MB limit.")

    try:
        image = Image.open(io.BytesIO(raw_bytes))
        image.verify()
        image = Image.open(io.BytesIO(raw_bytes))  # reopen after verify()
    except UnidentifiedImageError:
        raise HTTPException(status_code=400, detail="Could not read this file as an image.")

    try:
        class_name, confidence, top_k = predict_image(image, top_k=3)
    except ModelNotLoadedError as exc:
        raise HTTPException(status_code=503, detail=str(exc))

    info = get_disease_info(class_name)

    # Persist the uploaded image for history/report use
    ext = os.path.splitext(file.filename or "upload.jpg")[1] or ".jpg"
    stored_filename = f"{uuid.uuid4().hex}{ext}"
    stored_path = os.path.join(UPLOAD_DIR, stored_filename)
    with open(stored_path, "wb") as f:
        f.write(raw_bytes)

    result = schemas.PredictionResult(
        class_name=class_name,
        crop=info["crop"],
        disease=info["disease"],
        is_healthy=info["is_healthy"],
        confidence=confidence,
        severity=info["severity"],
        symptoms=info["symptoms"],
        causes=info["causes"],
        treatment=info["treatment"],
        prevention=info["prevention"],
        top_predictions=[
            schemas.TopPrediction(
                class_name=t["class_name"],
                label=get_disease_info(t["class_name"])["disease"],
                confidence=t["confidence"],
            )
            for t in top_k
        ],
    )
    return result