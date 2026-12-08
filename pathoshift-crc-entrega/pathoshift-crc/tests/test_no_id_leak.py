"""INV-03: as predições não dependem de image_id, nome de arquivo ou caminho."""
import shutil
from pathlib import Path

import numpy as np
import pytest

from pathoshift import model as M
from pathoshift.config import load_config
from pathoshift.data import data_root, load_manifest
from pathoshift.pipeline import features_for

RUN = Path("outputs/runs/e0_baseline/model.joblib")


@pytest.mark.skipif(not RUN.exists(), reason="treine o E0 antes")
def test_shuffled_renamed_ids_same_predictions(tmp_path):
    cfg = load_config("configs/e0_baseline.yaml")
    va = load_manifest("validation").sample(60, random_state=1).reset_index(drop=True)
    # copia as imagens para nomes aleatórios, sem rótulo no caminho nem no id
    fake = va.copy()
    rng = np.random.default_rng(0)
    for i, p in enumerate(va.image_path):
        new = tmp_path / f"img_{rng.integers(1e9)}_{i}.tif"
        shutil.copy(data_root() / p, new)
        fake.loc[i, "image_path"] = str(new)
    fake["image_id"] = [f"x{rng.integers(1e9)}" for _ in range(len(fake))]
    perm = rng.permutation(len(fake))
    fake = fake.iloc[perm].reset_index(drop=True)
    m = M.load(RUN)
    p1, c1 = M.predict(m, features_for(va, "validation", cfg, cache_dir=str(tmp_path / "c1")))
    p2, c2 = M.predict(m, features_for(fake, "validation", cfg, root="/", cache_dir=str(tmp_path / "c2")))
    assert np.array_equal(p1[perm], p2) and np.allclose(c1[perm], c2)
