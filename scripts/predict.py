"""Gera CSV no contrato (image_id,predicted_label,confidence) para validation ou robustness."""
import argparse
import time

import _common  # noqa: F401
import pandas as pd
from _common import ROOT

from pathoshift import model as M
from pathoshift.config import load_config
from pathoshift.data import load_manifest
from pathoshift.pipeline import features_for


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--split", choices=["validation", "robustness"], required=True)
    ap.add_argument("--out")
    ap.add_argument("--data-root")
    ap.add_argument("--no-cache", action="store_true")
    a = ap.parse_args()
    cfg = load_config(a.config)
    run = ROOT / "outputs/runs" / cfg["name"]
    if a.split == "robustness" and not (ROOT / "outputs/FROZEN_CHOICE.md").exists():
        raise SystemExit("INV-02: rode select_and_freeze.py antes de prever em robustness.")
    df = load_manifest(a.split, a.data_root)
    t = time.time()
    X = features_for(df, a.split, cfg, a.data_root,
                     cache_dir=str(ROOT / ("outputs/nocache" if a.no_cache else "outputs/cache")))
    pred, conf = M.predict(M.load(run / "model.joblib"), X)
    out = a.out or run / f"predictions_{a.split}.csv"
    pd.DataFrame({"image_id": df.image_id, "predicted_label": pred, "confidence": conf.round(6)}).to_csv(out, index=False)
    print(f"{out}: {len(df)} linhas em {time.time()-t:.1f}s")


if __name__ == "__main__":
    main()
