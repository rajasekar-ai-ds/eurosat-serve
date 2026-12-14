from fastapi import FastAPI, UploadFile, HTTPException, File, Request
import asyncio
from contextlib import asynccontextmanager
from PIL import Image
from PIL import UnidentifiedImageError
from predict import load_model, preprocess, predict
import io
from pathlib import Path
import logging
from logging_setup import setup_logging, request_id_var
import uuid
import time

logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent

MODELS_DIR = BASE_DIR / "models"
WEIGHTS_PATH = MODELS_DIR / "best.pt"
CLASSES_PATH = MODELS_DIR / "classes.json"

@asynccontextmanager
async def lifespan(app:FastAPI):
    #startup
    setup_logging("INFO")
    app.state.model, app.state.class_names = load_model(WEIGHTS_PATH, CLASSES_PATH)
    logger.info("model loaded", extra={'fields': {"no_of_classes": len(app.state.class_names), "weight_file_name": WEIGHTS_PATH.name}})
    yield
    #shutdown
    app.state.model = None
    app.state.class_names = None

app = FastAPI(lifespan=lifespan)

@app.middleware("http")
async def request_context(request: Request, call_next):
    rid = uuid.uuid4().hex
    token = request_id_var.set(rid)
    start = time.perf_counter()
    try:
        response = await call_next(request)
        total_ms = round((time.perf_counter() - start) * 1000, 2)
        logger.info("request", extra={'fields': {"method": request.method, "path": request.url.path, "status": response.status_code, "total_ms" : total_ms}})
        response.headers['X-Request-ID'] = rid
        return response
    except Exception as e:
        logger.exception("unhandled error", extra={"fields": {"method": request.method, "path": request.url.path, "status": response.status_code, "total_ms" : total_ms}})
        raise
    finally:
        request_id_var.reset(token)


@app.get('/health')
def health():
    if getattr(app.state, "model", None) is not None:
        return {"status" : "okay"}
    else:
        raise HTTPException(status_code=503, detail="Model is not loaded")

@app.post('/predict')
async def predict_(file:UploadFile = File(...)):
    if file.content_type and not file.content_type.startswith('image/'):
        raise HTTPException(415, "Declared content type doesn't start with image/")

    data = await file.read()
    if not data:
        raise HTTPException(400, "Data is empty")

    try:
        img = Image.open(io.BytesIO(data))
        img.load()
    except (UnidentifiedImageError, OSError):
        raise HTTPException(400, "Uploaded file is not in the expected type")

    model = app.state.model
    class_names = app.state.class_names

    x = preprocess(img)
    class_name, confidence = await asyncio.to_thread(predict, model, class_names, x)

    return {'class_name' : class_name , 'confidence' : round(confidence, 4), 'file_name' : file.filename}




