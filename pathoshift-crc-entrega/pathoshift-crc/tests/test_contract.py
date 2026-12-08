import glob

import pandas as pd
import pytest

from pathoshift.data import CLASSES, load_manifest

FILES = sorted(glob.glob("outputs/runs/*/predictions_*.csv")) + sorted(glob.glob("predictions_*.csv"))


@pytest.mark.parametrize("path", FILES)
def test_contract(path):
    split = "robustness" if "robustness" in path else "validation"
    df = pd.read_csv(path, dtype={"image_id": str})
    assert list(df.columns) == ["image_id", "predicted_label", "confidence"]
    assert df.image_id.is_unique
    assert set(df.image_id) == set(load_manifest(split).image_id)
    assert set(df.predicted_label) <= set(CLASSES)
    assert df.confidence.between(0, 1).all()
