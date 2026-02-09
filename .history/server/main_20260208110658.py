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

DEVICE = "cpu"  # если CUDA torch + NVIDIA — можно "cuda"

WEIGHTS = {
    2: os.path.join(BASE_DIR, "models", "002_lightweightSR_DIV2K_s64w8_SwinIR-S_x2.pth"),
    3: os.path.join(BASE_DIR, "models", "002_lightweightSR_DIV2K_s64w8_SwinIR-S_x3.pth"),
    4: os.path.join(BASE_DIR, "models", "002_lightweightSR_DIV2K_s64w8_SwinIR-S_x4.pth"),
}

# -----------------------------
# Helpers: bytes <-> images
# -----------------------------
def pil_to_bgr(img: Image.Image) -> np.ndarray:
    if img.mode != "RGB":
        img = img.convert("RGB")
    rgb = np.asarray(img)
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def bgr_to_png_bytes(bgr: np.ndarray) -> bytes:
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    out = Image.fromarray(rgb)
    buf = io.BytesIO()
    out.save(buf, format="PNG")
    return buf.getvalue()


# -----------------------------
# OCR-oriented preprocessing
# -----------------------------
def preprocess_text(bgr: np.ndarray) -> np.ndarray:
    """
    Для OCR: делает картинку контрастнее и "плоской":
    gray -> CLAHE -> unsharp -> adaptive threshold
    """
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

    # контраст
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    gray = clahe.apply(gray)

    # резкость (unsharp mask)
    blur = cv2.GaussianBlur(gray, (0, 0), 1.0)
    sharp = cv2.addWeighted(gray, 1.6, blur, -0.6, 0)

    # бинаризация (обычно лучше для чеков/доков)
    bin_img = cv2.adaptiveThreshold(
        sharp, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY,
        31, 10
    )

    return cv2.cvtColor(bin_img, cv2.COLOR_GRAY2BGR)


def preprocess_photo(bgr: np.ndarray) -> np.ndarray:
    """
    Для фото (не жёсткая бинаризация):
    denoise -> contrast -> mild sharpen
    """
    # лёгкое шумоподавление
    den = cv2.fastNlMeansDenoisingColored(bgr, None, 6, 6, 7, 21)

    # контраст в LAB
    lab = cv2.cvtColor(den, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l2 = clahe.apply(l)
    lab2 = cv2.merge([l2, a, b])
    out = cv2.cvtColor(lab2, cv2.COLOR_LAB2BGR)

    # мягкая резкость
    blur = cv2.GaussianBlur(out, (0, 0), 1.0)
    out = cv2.addWeighted(out, 1.3, blur, -0.3, 0)
    return out


def apply_preprocess(bgr: np.ndarray, mode: str) -> np.ndarray:
    mode = (mode or "text").lower().strip()
    if mode == "photo":
        return preprocess_photo(bgr)
    return preprocess_text(bgr)


# -----------------------------
# SwinIR lightweight builder
# -----------------------------
def build_lightweight(scale: int) -> SwinIR:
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
        raise FileNotFoundError(f"Не найден файл весов для x{scale}: {weight_path}")

    m = build_lightweight(scale)
    ckpt = torch.load(weight_path, map_location=DEVICE)
    state = ckpt["params"] if isinstance(ckpt, dict) and "params" in ckpt else ckpt

    m.load_state_dict(state, strict=True)
    m.eval().to(DEVICE)
    return m


# Загружаем доступные модели
MODELS = {}
for s, p in WEIGHTS.items():
    if os.path.exists(p):
        MODELS[s] = load_model(p, s)

if not MODELS:
    raise RuntimeError("Не найдено ни одного файла весов в server/models")


def swinir_sr(bgr: np.ndarray, scale: int) -> np.ndarray:
    if scale not in MODELS:
        raise ValueError(f"scale={scale} недоступен. Доступно: {sorted(MODELS.keys())}")

    m = MODELS[scale]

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

    y = y.squeeze(0).clamp(0, 1).cpu().numpy()
    y = np.transpose(y, (1, 2, 0))
    y = (y * 255.0).round().astype(np.uint8)
    return cv2.cvtColor(y, cv2.COLOR_RGB2BGR)


# -----------------------------
# API
# -----------------------------
@app.get("/health")
def health():
    return {"ok": True, "device": DEVICE, "scales": sorted(MODELS.keys())}


@app.post("/preprocess")
async def preprocess(file: UploadFile = File(...), mode: str = Form("text")):
    data = await file.read()
    img = Image.open(io.BytesIO(data))
    bgr = pil_to_bgr(img)
    out = apply_preprocess(bgr, mode)
    return Response(content=bgr_to_png_bytes(out), media_type="image/png")


@app.post("/upscale")
async def upscale(
    file: UploadFile = File(...),
    scale: int = Form(2),
    preprocess: int = Form(1),
    mode: str = Form("text"),
):
    if scale not in MODELS:
        return Response(
            content=f"Scale x{scale} недоступен. Доступно: {sorted(MODELS.keys())}".encode("utf-8"),
            media_type="text/plain",
            status_code=400,
        )

    data = await file.read()
    img = Image.open(io.BytesIO(data))
    bgr = pil_to_bgr(img)

    # 1) SR
    out_bgr = swinir_sr(bgr, scale)

    # 2) OCR preprocess (по умолчанию включён)
    if preprocess == 1:
        out_bgr = apply_preprocess(out_bgr, mode)

    return Response(content=bgr_to_png_bytes(out_bgr), media_type="image/png")
    