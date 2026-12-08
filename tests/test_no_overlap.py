from pathoshift.data import load_manifest


def test_no_overlap():
    tr, va, rb = (load_manifest(s) for s in ("train", "validation", "robustness"))
    assert not set(tr.image_path) & set(va.image_path)
    assert not set(tr.image_id) & set(va.image_id)
    assert set(rb.source_image_id) == set(va.image_id)
