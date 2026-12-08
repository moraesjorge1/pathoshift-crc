"""Features clássicas: estatísticas de cor (RGB/HSV/LAB), histograma HSV, LBP e GLCM.

Entrada: só pixels (FR-04). Saída: vetor float32 de tamanho fixo.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed
from skimage.color import rgb2gray, rgb2hsv, rgb2lab
from skimage.feature import graycomatrix, graycoprops, local_binary_pattern

GLCM_PROPS = ("contrast", "dissimilarity", "homogeneity", "energy", "correlation", "ASM")
DEFAULT_CFG = {"color_stats": True, "hsv_hist_bins": 16, "lbp": [[8, 1], [16, 2]], "glcm": {"distances": [1, 3]}}


def _stats(ch: np.ndarray) -> list[float]:
    flat = ch.reshape(-1, ch.shape[-1]).astype(np.float64)
    q = np.percentile(flat, [10, 50, 90], axis=0)
    return [*flat.mean(0), *flat.std(0), *q.ravel()]


def extract(img: np.ndarray, cfg: dict | None = None) -> np.ndarray:
    cfg = cfg or DEFAULT_CFG
    f: list[float] = []
    hsv = rgb2hsv(img)
    if cfg.get("color_stats", True):
        f += _stats(img / 255.0) + _stats(hsv) + _stats(rgb2lab(img) / 100.0)
    bins = cfg.get("hsv_hist_bins", 0)
    if bins:
        for c in range(3):
            h, _ = np.histogram(hsv[..., c], bins=bins, range=(0, 1))
            f += list(h / h.sum())
    gray = (rgb2gray(img) * 255).astype(np.uint8)
    for p, r in cfg.get("lbp", []):
        lbp = local_binary_pattern(gray, p, r, method="uniform")
        h, _ = np.histogram(lbp, bins=p + 2, range=(0, p + 2))
        f += list(h / h.sum())
    glcm = cfg.get("glcm")
    if glcm:
        g = graycomatrix(gray // 4, distances=glcm["distances"], angles=[0, np.pi / 4, np.pi / 2, 3 * np.pi / 4],
                         levels=64, symmetric=True, normed=True)
        for prop in GLCM_PROPS:
            f += list(graycoprops(g, prop).mean(axis=1))  # média sobre ângulos, por distância
    return np.asarray(f, dtype=np.float32)


def cfg_hash(*parts) -> str:
    return hashlib.sha1(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()[:10]


def extract_many(load_fns, cfg: dict, n_jobs: int = 4) -> np.ndarray:
    """load_fns: lista de callables sem argumento que devolvem a imagem RGB já transformada."""
    rows = Parallel(n_jobs=n_jobs, batch_size=64)(delayed(lambda fn: extract(fn(), cfg))(fn) for fn in load_fns)
    return np.stack(rows)


def cached(path: Path, compute):
    path = Path(path)
    if path.exists():
        return np.load(path)
    x = compute()
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, x)
    return x
