"""Aumentação de cor e qualidade, só no treino (proposta (b)). Faixas fixadas a priori (FR-13).

RNG determinístico por (seed_global, índice_da_imagem, cópia).
"""
from __future__ import annotations

import numpy as np
from skimage.color import hed2rgb, rgb2hed

from .perturb import gaussian_blur, gaussian_noise, jpeg


def hed_jitter(img, rng, scale, shift):
    hed = rgb2hed(img)
    # só H e E; DAB (canal 3) não existe em H&E e deslocá-lo gera tons verdes/amarelos irreais
    a = np.r_[rng.uniform(*scale, size=2), 1.0]
    b = np.r_[rng.uniform(*shift, size=2), 0.0]
    out = hed2rgb(hed * a + b)
    return np.round(np.clip(out, 0, 1) * 255).astype(np.uint8)


def brightness_contrast(img, rng, rng_range):
    b, c = rng.uniform(*rng_range, size=2)
    x = img.astype(np.float64)
    mean = x.mean()
    return np.clip(np.round(((x - mean) * c + mean) * b), 0, 255).astype(np.uint8)


def augment(img: np.ndarray, cfg: dict, seed: int, index: int, copy: int) -> np.ndarray:
    rng = np.random.default_rng([int(seed), int(index), int(copy)])
    if rng.random() < cfg["hed_jitter"]["p"]:
        img = hed_jitter(img, rng, cfg["hed_jitter"]["scale"], cfg["hed_jitter"]["shift"])
    if rng.random() < cfg["brightness_contrast"]["p"]:
        img = brightness_contrast(img, rng, cfg["brightness_contrast"]["range"])
    if rng.random() < cfg["blur"]["p"]:
        img = gaussian_blur(img, rng.uniform(*cfg["blur"]["sigma"]))
    if rng.random() < cfg["noise"]["p"]:
        img = gaussian_noise(img, rng.uniform(*cfg["noise"]["sigma"]), rng.integers(2**31))
    if rng.random() < cfg["jpeg"]["p"]:
        img = jpeg(img, int(rng.integers(cfg["jpeg"]["quality"][0], cfg["jpeg"]["quality"][1] + 1)))
    return img
