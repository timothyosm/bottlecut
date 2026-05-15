from __future__ import annotations

import os
import threading
from functools import lru_cache

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import Response

from background import BackgroundRemover, ImageTooLarge, RemoveError


MAX_UPLOAD_BYTES = 10 * 1024 * 1024

app = FastAPI()
_model_lock = threading.Lock()


@lru_cache(maxsize=1)
def get_remover() -> BackgroundRemover:
    model_path = os.getenv("SEGMENTATION_MODEL_PATH", "models/u2net.onnx")
    return BackgroundRemover(model_path)


@app.post("/remove-background")
async def remove_background(image: UploadFile = File(...)) -> Response:
    data = await image.read()
    if not data:
        raise HTTPException(status_code=400, detail='multipart field "image" is required')
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="image upload is larger than 10 MB")

    try:
        with _model_lock:
            output = get_remover().remove_background(data)
    except ImageTooLarge as error:
        raise HTTPException(status_code=413, detail=str(error)) from error
    except RemoveError as error:
        raise HTTPException(status_code=error.status_code, detail=str(error)) from error

    return Response(content=output, media_type="image/png")
