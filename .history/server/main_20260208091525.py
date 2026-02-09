import io
import os
import sys

import numpy as np
import cv2
import torch
from PIL import Image
from fastapi import FastAPI, UploadFile, File, Form, Response
from fastapi.middleware.cors import CORSMiddleware

# --- чтобы импортировать SwinIR/models/... из папки OCR-SWINIR/SwinIR ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))                 # .../OCR-SWINIR/server
PROJECT_DIR = os.path.abspath(os.path.join(BASE_DIR, ".."))           # .../OCR-SWINIR
SWINIR_DIR = os.path.join(PROJECT_DIR, "SwinIR")                      # .../OCR-SWINIR/SwinIR
if SWINIR_DIR not in sys.path:
    sys.path.insert(0, SWINIR_DIR)

from models.network_swinir import SwinIR  # это из OCR-SWINIR/SwinIR/models/network_swinir.py

app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

DEVICE = "cpu"  # если есть CUDA-версия torch и NVIDIA — можно "cuda"

WEIGHT_PATH = os.path.join(BASE_DIR, "models", "002_lightweightSR_DIV2K_s64w8_SwinIR-S_x4.pth")

# lightweightSR x4 конфиг
model = SwinIR(
    upscale=4,
    in_chans=3,
    img_size=64,
    window_size=8,
    img_range=1.0,
    depths=[6, 6, 6, 6, 6, 6],
    embed_dim=180,
    num_heads=[6, 6, 6, 6, 6, 6],
    mlp_ratio=2,
    upsampler="pixelshuffle",
    resi_connection="1conv",
)

ckpt = torch.load(WEIGHT_PATH, map_location=DEVICE)
model.load_state_dict(ckpt["params"] if "params" in ckpt else ckpt, strict=True)
model.eval().to(DEVICE)


def pil_to_bgr(img: Image.Image) -> np.ndarray:
    if img.mode != "RGB":
        img = img.convert("RGB")
    rgb = np.asarray(img)
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    return bgr


def bgr_to_png_bytes(bgr: np.ndarray) -> bytes:
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    out = Image.fromarray(rgb)
    buf = io.BytesIO()
    out.save(buf, format="PNG")
    return buf.getvalue()


def swinir_x4(bgr: np.ndarray) -> np.ndarray:
    # uint8 BGR -> float RGB tensor 0..1, NCHW
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    x = torch.from_numpy(np.transpose(rgb, (2, 0, 1))).unsqueeze(0).to(DEVICE)

    # pad до кратности window_size=8
    _, _, h, w = x.shape
    pad_h = (8 - (h % 8)) % 8
    pad_w = (8 - (w % 8)) % 8
    if pad_h or pad_w:
        x = torch.nn.functional.pad(x, (0, pad_w, 0, pad_h), mode="reflect")

    with torch.no_grad():
        y = model(x)

    # убрать pad с учётом scale=4
    if pad_h or pad_w:
        y = y[:, :, : h * 4, : w * 4]

    y = y.squeeze(0).clamp(0, 1).cpu().numpy()  # CHW
    y = np.transpose(y, (1, 2, 0))              # HWC RGB
    y = (y * 255.0).round().astype(np.uint8)
    out_bgr = cv2.cvtColor(y, cv2.COLOR_RGB2BGR)
    return out_bgr


@app.post("/upscale")
async def upscale(file: UploadFile = File(...), scale: int = Form(4)):
    if scale != 4:
        return Response(
            content="Эта модель только x4. Выбери scale=4.".encode("utf-8"),
            media_type="text/plain",
            status_code=400,
        )

    data = await file.read()
    img = Image.open(io.BytesIO(data))
    bgr = pil_to_bgr(img)

    out_bgr = swinir_x4(bgr)
    png = bgr_to_png_bytes(out_bgr)
    return Response(content=png, media_type="image/png")


@app.get("/health")
def health():
    return {"ok": True}
