from contextlib import asynccontextmanager
import io
import json

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from PIL import Image

from generator import generate_glb, get_session

MAX_FILE_BYTES = 10 * 1024 * 1024


@asynccontextmanager
async def lifespan(_app: FastAPI):
    get_session()
    yield


app = FastAPI(title="Kocomoto 3D", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["X-Kocomoto-Warnings"],
)


def _torch_cuda_available() -> bool:
    try:
        import torch

        return bool(torch.cuda.is_available())
    except Exception:
        return False


@app.get("/health")
def health():
    return {"status": "ok", "gpu": _torch_cuda_available(), "version": "1"}


@app.post("/generate-3d")
async def generate(
    front_image: UploadFile = File(...),
    side_image: UploadFile = File(...),
    frame_width_mm: float = Form(...),
    lens_width_mm: float = Form(...),
    lens_height_mm: float = Form(...),
    bridge_width_mm: float = Form(...),
    temple_length_mm: float = Form(...),
    mode: str = Form("extrusion"),
):
    if mode not in ("extrusion", "ai"):
        raise HTTPException(status_code=400, detail="Mode harus 'extrusion' atau 'ai'.")

    dims = {
        "frame_width_mm": frame_width_mm,
        "lens_width_mm": lens_width_mm,
        "lens_height_mm": lens_height_mm,
        "bridge_width_mm": bridge_width_mm,
        "temple_length_mm": temple_length_mm,
    }
    for k, v in dims.items():
        if not (1.0 <= v <= 300.0):
            raise HTTPException(
                status_code=400, detail=f"Ukuran {k} harus antara 1 dan 300 mm."
            )

    front_bytes = await front_image.read()
    side_bytes = await side_image.read()
    if len(front_bytes) > MAX_FILE_BYTES or len(side_bytes) > MAX_FILE_BYTES:
        raise HTTPException(status_code=400, detail="Ukuran file maksimal 10 MB.")

    try:
        front_img = Image.open(io.BytesIO(front_bytes))
        side_img = Image.open(io.BytesIO(side_bytes))
    except Exception:
        raise HTTPException(status_code=400, detail="File gambar tidak valid.")

    try:
        glb, warnings = await run_in_threadpool(
            generate_glb, front_img, side_img, dims, mode
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Gagal membuat model 3D: {e}")

    return Response(
        content=glb,
        media_type="model/gltf-binary",
        headers={"X-Kocomoto-Warnings": json.dumps(warnings)},
    )
