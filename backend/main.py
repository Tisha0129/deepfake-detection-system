
from pathlib import Path
import tempfile
import shutil

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from image_detector import predict_image
from video_detector import predict_video

BASE_DIR = Path(__file__).resolve().parent
MAX_UPLOAD_MB = 200

ALLOWED_IMAGE_TYPES = {"image/jpeg", "image/png", "image/jpg"}

ALLOWED_VIDEO_TYPES = {
    "video/mp4",
    "video/quicktime",
    "video/x-msvideo",
    "video/x-matroska",
    "application/octet-stream"
}

app = FastAPI(
    title="AI-Based Synthetic Media Detection API",
    description="Image and video deepfake screening using a fine-tuned ResNet18 model.",
    version="1.0.0",
)

# CORS Configuration
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "https://deepfake-detection-system-frontend.onrender.com"
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


async def save_upload(upload: UploadFile, suffix: str) -> Path:
    content = await upload.read()

    if not content:
        raise HTTPException(
            status_code=400,
            detail="The uploaded file is empty."
        )

    if len(content) > MAX_UPLOAD_MB * 1024 * 1024:
        raise HTTPException(
            status_code=413,
            detail=f"File is too large. Maximum size is {MAX_UPLOAD_MB} MB."
        )

    temp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)

    try:
        temp.write(content)
        temp.close()
        return Path(temp.name)

    except Exception:
        temp.close()
        Path(temp.name).unlink(missing_ok=True)
        raise


@app.get("/")
def root():
    return {
        "message": "Synthetic Media Detection API is running",
        "docs": "/docs",
        "health": "/health"
    }


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/api/predict/image")
async def predict_image_endpoint(file: UploadFile = File(...)):

    if file.content_type not in ALLOWED_IMAGE_TYPES:
        raise HTTPException(
            status_code=415,
            detail="Upload a JPG, JPEG, or PNG image."
        )

    path = await save_upload(
        file,
        Path(file.filename or "image.jpg").suffix or ".jpg"
    )

    try:
        return predict_image(path)

    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc))

    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Image analysis failed: {exc}"
        )

    finally:
        path.unlink(missing_ok=True)


@app.post("/api/predict/video")
async def predict_video_endpoint(file: UploadFile = File(...)):

    suffix = Path(file.filename or "video.mp4").suffix or ".mp4"

    if file.content_type not in ALLOWED_VIDEO_TYPES and suffix.lower() not in {
        ".mp4", ".mov", ".avi", ".mkv"
    }:
        raise HTTPException(
            status_code=415,
            detail="Upload an MP4, MOV, AVI, or MKV video."
        )

    path = await save_upload(file, suffix)

    try:
        return predict_video(path)

    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc))

    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Video analysis failed: {exc}"
        )

    finally:
        path.unlink(missing_ok=True)

@app.api_route("/", methods=["GET", "HEAD"])
async def home():
    return {"message": "Deepfake Detection API is running"}