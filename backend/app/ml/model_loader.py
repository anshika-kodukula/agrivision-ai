import logging
import os
import threading
from typing import Optional

import numpy as np
from PIL import Image

from app.config import settings
from app.ml.disease_info import CLASS_NAMES

logger = logging.getLogger("agrivision.model")

_model = None
_model_lock = threading.Lock()
_load_error: Optional[str] = None


class ModelNotLoadedError(RuntimeError):
    pass


def load_model():
    global _model, _load_error

    with _model_lock:

        if _model is not None:
            return _model

        model_path = settings.MODEL_PATH

        if not os.path.exists(model_path):
            _load_error = f"Model not found: {model_path}"
            logger.warning(_load_error)
            return None

        try:
            import tensorflow as tf
            from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

            _model = tf.keras.models.load_model(
                model_path,
                custom_objects={
                    "preprocess_input": preprocess_input
                }
            )

            logger.info("Model loaded successfully")

            return _model


        except Exception as exc:
            _load_error = str(exc)
            logger.exception(_load_error)
            return None



def is_ready():
    return _model is not None



def get_load_error():
    return _load_error



def preprocess_image(image):

    size = settings.MODEL_INPUT_SIZE

    image = image.convert("RGB")
    image = image.resize((size,size))

    arr = np.asarray(image,dtype=np.float32)

    arr = np.expand_dims(arr,axis=0)

    return arr



def predict_image(image, top_k=3):

    model = _model or load_model()

    if model is None:
        raise ModelNotLoadedError(
            _load_error or "Model not loaded"
        )


    batch = preprocess_image(image)


    predictions = model.predict(
        batch,
        verbose=0
    )[0]


    indices = np.argsort(predictions)[::-1][:top_k]


    results=[]

    for i in indices:
        results.append(
            {
                "class_name": CLASS_NAMES[i],
                "confidence": float(predictions[i])
            }
        )


    return (
        results[0]["class_name"],
        results[0]["confidence"],
        results
    )