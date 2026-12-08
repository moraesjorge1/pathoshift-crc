"""Monta, para cada linha de manifesto, a função que carrega a imagem já transformada.

Ordem: leitura -> [perturbação de robustez] -> [aumentação (só treino)] -> [Reinhard] -> features.
A aumentação simula variação de aquisição, por isso vem antes da normalização, que é aplicada igual em todos os splits.
"""
from __future__ import annotations

from functools import partial

import numpy as np

from .data import read_image
from .features import cached, cfg_hash, extract_many
from .perturb import apply_perturbation


def _load(path, root, perturb=None, aug=None, norm=None):
    img = read_image(path, root)
    if perturb:
        img = apply_perturbation(img, *perturb)
    if aug:
        from .augment import augment
        img = augment(img, *aug)
    if norm:
        from .preprocess import reinhard
        img = reinhard(img, norm)
    return img


def norm_params(cfg):
    r = cfg.get("preprocess", {}).get("reinhard", {})
    if not r.get("enabled"):
        return None
    from .preprocess import load_target
    return {**r, "target": load_target(cfg)}


def loaders(df, split, cfg, root=None, aug_copy=None):
    norm = norm_params(cfg)
    fns = []
    for i, row in enumerate(df.itertuples(index=False)):
        if split == "robustness":
            fns.append(partial(_load, row.source_image_path, root,
                               perturb=(row.perturbation, row.parameters, row.seed), norm=norm))
        else:
            aug = (cfg["augment"], cfg["seed"], i, aug_copy) if aug_copy is not None else None
            fns.append(partial(_load, row.image_path, root, aug=aug, norm=norm))
    return fns


def features_for(df, split, cfg, root=None, aug_copy=None, cache_dir="outputs/cache"):
    key = cfg_hash(split, aug_copy, cfg.get("preprocess"), cfg["features"],
                   cfg.get("augment") if aug_copy is not None else None, cfg["seed"], len(df))
    tag = f"{split}" + (f"_aug{aug_copy}" if aug_copy is not None else "")
    return cached(f"{cache_dir}/{tag}_{key}.npy",
                  lambda: extract_many(loaders(df, split, cfg, root, aug_copy), cfg["features"], cfg.get("threads", 4)))


def train_matrix(df, cfg, root=None):
    X = [features_for(df, "train", cfg, root)]
    y = [df.label.to_numpy()]
    aug = cfg.get("augment", {})
    if aug.get("enabled"):
        for k in range(aug.get("copies", 1)):
            X.append(features_for(df, "train", cfg, root, aug_copy=k))
            y.append(df.label.to_numpy())
    return np.vstack(X), np.concatenate(y)
