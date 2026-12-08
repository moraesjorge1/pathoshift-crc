"""Normalização de cor Reinhard em CIELAB com máscara de tecido (proposta (a), spec FR-12, D6).

Fundo: L* > tissue_L_thresh e saturação HSV < tissue_sat_thresh (limiares confirmados na EDA).
Alvo: média, sobre as imagens de TREINO, da média e do desvio LAB dos pixels de tecido (INV-04).
Só os pixels de tecido são transformados; se a fração de tecido for < min_tissue_frac, a imagem fica inalterada.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed
import warnings

from skimage.color import lab2rgb, rgb2hsv, rgb2lab

warnings.filterwarnings("ignore", message="Conversion from CIE-LAB")  # pixels fora do gamut são cortados (esperado)

from .data import read_image

TARGET_PATH = Path(__file__).resolve().parents[2] / "outputs/reinhard_target.json"


def tissue_mask(img, lab, p):
    return ~((lab[..., 0] > p["tissue_L_thresh"]) & (rgb2hsv(img)[..., 1] < p["tissue_sat_thresh"]))


def _tissue_stats(img, p):
    lab = rgb2lab(img)
    m = tissue_mask(img, lab, p)
    if m.mean() < p["min_tissue_frac"]:
        return None
    t = lab[m]
    return np.concatenate([t.mean(0), t.std(0)])


def fit_target(train_df, cfg, root=None, path=TARGET_PATH):
    p = cfg["preprocess"]["reinhard"]
    st = Parallel(n_jobs=cfg.get("threads", 4), batch_size=64)(
        delayed(lambda q: _tissue_stats(read_image(q, root), p))(q) for q in train_df.image_path)
    st = np.stack([s for s in st if s is not None])
    target = {"mean": st[:, :3].mean(0).tolist(), "std": st[:, 3:].mean(0).tolist(), "n_images": len(st),
              "source": "train.csv"}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(target, indent=2))
    return target


def load_target(cfg=None, path=TARGET_PATH):
    return json.loads(Path(path).read_text())


def reinhard(img: np.ndarray, p: dict) -> np.ndarray:
    lab = rgb2lab(img)
    m = tissue_mask(img, lab, p)
    if m.mean() < p["min_tissue_frac"]:
        return img
    t = lab[m]
    mu, sd = t.mean(0), t.std(0) + 1e-6
    mt, st = np.asarray(p["target"]["mean"]), np.asarray(p["target"]["std"])
    lab[m] = (t - mu) / sd * st + mt
    lab[..., 0] = np.clip(lab[..., 0], 0, 100)
    return np.round(np.clip(lab2rgb(lab), 0, 1) * 255).astype(np.uint8)
