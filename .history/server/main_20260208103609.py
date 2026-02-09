import io
import os
import sys

import numpy as np
import cv2
import torch
from PIL import Image
from fastapi import FastAPI, UploadFile, File, Form, Response
from fastapi.middleware.cors import CORSMiddleware

# -----------------------------
# Paths: make SwinIR importable
# -----------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))          # .../ocr-swinir/server
PROJECT_DIR = os.path.abspath(os.path.join(BASE_DIR, ".."))    # .../ocr-swinir

if PROJECT_DIR not in sys.path:
    sys.path.insert(0, PROJECT_DIR)

# SwinIR code lives in: ../SwinIR/models/network_swinir.py
from SwinIR.models.network_swinir import SwinIR


# -----------------------------
# FastAPI
# -----------------------------
app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

DEVICE = "cpu"  # если есть CUDA torch + NVIDIA — можно заменить на "cuda"

WEIGHT_X2 = os.path.join(BASE_DIR, "models", "002_lightweightSR_DIV2K_s64w8_SwinIR-S_x2.pth")
WEIGHT_X4 = os.path.join(BASE_DIR, "models", "002_lightweightSR_DIV2K_s64w8_SwinIR-S_x4.pth")


# -----------------------------
# Helpers: image <-> bytes
# -----------------------------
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


# -----------------------------
# SwinIR lightweight SR models
# -----------------------------
def build_lightweight(scale: int) -> SwinIR:
    # Это соответствует 002_lightweightSR_DIV2K_s64w8_SwinIR-S_x{2,4}.pth
    return SwinIR(
        upscale=scale,
        in_chans=3,
        img_size=64,
        window_size=8,
        img_range=1.0,
        depths=[6, 6, 6, 6],
        embed_dim=60,
        num_heads=[6, 6, 6, 6],
        mlp_ratio=2,
        upsampler="pixelshuffledirect",
        resi_connection="1conv",
    )


def load_model(weight_path: str, scale: int) -> SwinIR:
    if not os.path.exists(weight_path):
        raise FileNotFoundError(f"Не найден файл весов: {weight_path}")

    m = build_lightweight(scale)
    ckpt = torch.load(weight_path, map_location=DEVICE)
    state = ckpt["params"] if isinstance(ckpt, dict) and "params" in ckpt else ckpt

    m.load_state_dict(state, strict=True)
    m.eval().to(DEVICE)
    return m


# Загружаем оба варианта при старте
model_x2 = load_model(WEIGHT_X2, 2)
model_x4 = load_model(WEIGHT_X4, 4)


def swinir_sr(bgr: np.ndarray, scale: int) -> np.ndarray:
    if scale not in (2, 4):
        raise ValueError("scale must be 2 or 4")

    m = model_x2 if scale == 2 else model_x4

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
        y = m(x)

    # убрать pad с учётом scale
    if pad_h or pad_w:
        y = y[:, :, : h * scale, : w * scale]

    y = y.squeeze(0).clamp(0, 1).cpu().numpy()  # CHW
    y = np.transpose(y, (1, 2, 0))              # HWC RGB
    y = (y * 255.0).round().astype(np.uint8)
    out_bgr = cv2.cvtColor(y, cv2.COLOR_RGB2BGR)
    return out_bgr


# -----------------------------
# API
# -----------------------------
@app.get("/health")
def health():
    return {"ok": True, "device": DEVICE, "scales": [2, 4]}


@app.post("/upscale")
async def upscale(file: UploadFile = File(...), scale: int = Form(4)):
    if scale not in (2, 4):
        return Response(
            content="Поддерживается только x2 и x4.".encode("utf-8"),
            media_type="text/plain",
            status_code=400,
        )

    data = await file.read()
    img = Image.open(io.BytesIO(data))
    bgr = pil_to_bgr(img)

    out_bgr = swinir_sr(bgr, scale)
    png = bgr_to_png_bytes(out_bgr)
    return Response(content=png, media_type="image/png")
