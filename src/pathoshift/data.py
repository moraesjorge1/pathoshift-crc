"""Leitura de manifestos e imagens. O modelo recebe apenas pixels (FR-04)."""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile

CLASSES = ["ADI", "BACK", "DEB", "LYM", "MUC", "MUS", "NORM", "STR", "TUM"]
SPLITS = {"train": "train.csv", "validation": "validation.csv",
          "robustness": "robustness.csv", "labels": "labels.csv"}
DEFAULT_DATA_ROOT = "/home/moraesjorge/Downloads/PathoShift-CRC-images"


def data_root(root: str | os.PathLike | None = None) -> Path:
    return Path(root or os.environ.get("PATHOSHIFT_DATA_ROOT") or DEFAULT_DATA_ROOT)


def load_manifest(split: str, root=None) -> pd.DataFrame:
    """Lê um manifesto; para robustness, expõe a coluna image_path = source_image_path."""
    df = pd.read_csv(data_root(root) / "manifests" / SPLITS[split], dtype=str)
    if split == "robustness":
        df["image_path"] = df["source_image_path"]
    return df


def read_image(rel_path: str, root=None) -> np.ndarray:
    """Retorna RGB uint8 (H, W, 3)."""
    img = tifffile.imread(data_root(root) / rel_path)
    if img.ndim == 2:
        img = np.stack([img] * 3, axis=-1)
    return np.ascontiguousarray(img[..., :3]).astype(np.uint8)
