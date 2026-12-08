"""FR-02/FR-03: contagens, balanceamento, leitura das imagens e ausência de sobreposição."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from pathoshift.data import CLASSES, data_root, load_manifest, read_image  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root")
    ap.add_argument("--skip-images", action="store_true")
    a = ap.parse_args()
    root = data_root(a.data_root)
    tr, va, rb, lb = (load_manifest(s, root) for s in ("train", "validation", "robustness", "labels"))
    checks = {
        "train 9000": len(tr) == 9000,
        "validation 2250": len(va) == 2250,
        "robustness 2250": len(rb) == 2250,
        "labels 11250": len(lb) == 11250,
        "train 1000/classe": (tr.label.value_counts().reindex(CLASSES) == 1000).all(),
        "validation 250/classe": (va.label.value_counts().reindex(CLASSES) == 250).all(),
        "sem overlap de caminhos": not set(tr.image_path) & set(va.image_path),
        "sem overlap de ids": not set(tr.image_id) & set(va.image_id),
        "robustez -> validação": set(rb.source_image_id) == set(va.image_id),
        "robustez caminhos = validação": set(rb.source_image_path) == set(va.image_path),
        "ids únicos": tr.image_id.is_unique and va.image_id.is_unique and rb.image_id.is_unique,
    }
    if not a.skip_images:
        bad = []
        for p in list(tr.image_path) + list(va.image_path):
            try:
                if read_image(p, root).shape != (224, 224, 3):
                    bad.append(p)
            except Exception:  # noqa: BLE001
                bad.append(p)
        checks[f"11250 imagens abrem 224x224x3 ({len(bad)} falhas)"] = not bad
    for k, v in checks.items():
        print(("OK  " if v else "FAIL"), k)
    print("perturbações:", rb.perturbation.value_counts().to_dict())
    sys.exit(0 if all(checks.values()) else 1)


if __name__ == "__main__":
    main()
