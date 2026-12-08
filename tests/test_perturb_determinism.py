import numpy as np
import pytest

from pathoshift.data import load_manifest, read_image
from pathoshift.perturb import PERTURBATIONS, apply_perturbation, parse_params, perturb_row


@pytest.fixture(scope="module")
def rows():
    rb = load_manifest("robustness")
    return [rb[rb.perturbation == k].iloc[0] for k in PERTURBATIONS]


def test_all_types_present():
    assert set(load_manifest("robustness").perturbation) == set(PERTURBATIONS)


def test_deterministic_and_changes_pixels(rows):
    for r in rows:
        a, b = perturb_row(r, read_image), perturb_row(r, read_image)
        src = read_image(r["source_image_path"])
        assert a.dtype == np.uint8 and a.shape == src.shape
        assert np.array_equal(a, b), r["perturbation"]
        assert not np.array_equal(a, src), r["perturbation"]


def test_noise_depends_on_seed():
    img = np.full((8, 8, 3), 128, np.uint8)
    assert not np.array_equal(apply_perturbation(img, "gaussian_noise", "stddev=12", 1),
                              apply_perturbation(img, "gaussian_noise", "stddev=12", 2))


def test_brightness_formula():
    img = np.array([[[0, 128, 255]]], np.uint8)
    out = apply_perturbation(img, "brightness_contrast", "brightness=0.15;contrast=1.20", 0)
    expected = np.round(np.clip((img / 255 - 0.5) * 1.2 + 0.5 + 0.15, 0, 1) * 255)
    assert np.array_equal(out, expected.astype(np.uint8))
    assert parse_params("brightness=0.15;contrast=1.20") == {"brightness": 0.15, "contrast": 1.2}
