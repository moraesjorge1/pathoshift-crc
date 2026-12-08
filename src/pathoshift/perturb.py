"""Aplica as perturbações de robustness.csv de forma determinística (FR-08).

Semântica adotada (spec §15, D1–D4):
- brightness_contrast: x em [0,1]; y = clip((x - 0.5)*contrast + 0.5 + brightness, 0, 1)
- jpeg: Pillow, quality da linha, subsampling padrão (4:2:0)
- gaussian_blur: cv2.GaussianBlur, ksize automático, sigma da linha, borda reflect
- gaussian_noise: default_rng(seed).normal(0, stddev) em escala 0-255, por canal, clip + round
"""
from __future__ import annotations

import io

import cv2
import numpy as np
from PIL import Image

PERTURBATIONS = ("brightness_contrast", "jpeg", "gaussian_blur", "gaussian_noise")


def parse_params(s: str) -> dict[str, float]:
    return {k.strip(): float(v) for k, v in (kv.split("=") for kv in s.split(";") if kv)}


def brightness_contrast(img, brightness, contrast):
    x = img.astype(np.float64) / 255.0
    y = np.clip((x - 0.5) * contrast + 0.5 + brightness, 0.0, 1.0)
    return np.round(y * 255.0).astype(np.uint8)


def jpeg(img, quality):
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, format="JPEG", quality=int(quality))
    buf.seek(0)
    return np.asarray(Image.open(buf).convert("RGB"), dtype=np.uint8)


def gaussian_blur(img, sigma):
    return cv2.GaussianBlur(img, (0, 0), sigmaX=sigma, sigmaY=sigma, borderType=cv2.BORDER_REFLECT_101)


def gaussian_noise(img, stddev, seed):
    rng = np.random.default_rng(int(seed))
    y = img.astype(np.float64) + rng.normal(0.0, stddev, size=img.shape)
    return np.clip(np.round(y), 0, 255).astype(np.uint8)


def apply_perturbation(img: np.ndarray, kind: str, params: str | dict, seed: int | str) -> np.ndarray:
    p = parse_params(params) if isinstance(params, str) else params
    if kind == "brightness_contrast":
        return brightness_contrast(img, p["brightness"], p["contrast"])
    if kind == "jpeg":
        return jpeg(img, p["quality"])
    if kind == "gaussian_blur":
        return gaussian_blur(img, p["sigma"])
    if kind == "gaussian_noise":
        return gaussian_noise(img, p["stddev"], seed)
    raise ValueError(f"perturbação desconhecida: {kind}")


def perturb_row(row, read_fn) -> np.ndarray:
    """row: linha de robustness.csv; read_fn(path)->RGB uint8."""
    return apply_perturbation(read_fn(row["source_image_path"]), row["perturbation"], row["parameters"], row["seed"])
