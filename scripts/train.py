"""Treina uma config: features de treino (+aumentação), busca de C na validação limpa, salva o run."""
import argparse
import json
import platform
import resource
import time
from datetime import datetime

import _common  # noqa: F401
from _common import ROOT

from pathoshift import model as M
from pathoshift.config import load_config
from pathoshift.data import load_manifest
from pathoshift.features import cfg_hash
from pathoshift.metrics import summarize
from pathoshift.pipeline import features_for, train_matrix


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--data-root")
    a = ap.parse_args()
    cfg = load_config(a.config)
    run = ROOT / "outputs/runs" / cfg["name"]
    run.mkdir(parents=True, exist_ok=True)
    tr, va = load_manifest("train", a.data_root), load_manifest("validation", a.data_root)
    if cfg.get("preprocess", {}).get("reinhard", {}).get("enabled"):
        from pathoshift.preprocess import fit_target
        fit_target(tr, cfg, a.data_root)  # INV-04: alvo só do treino
    t0 = time.time()
    Xtr, ytr = train_matrix(tr, cfg, a.data_root)
    Xva = features_for(va, "validation", cfg, a.data_root)
    t1 = time.time()
    m, C, scores = M.fit_select(Xtr, ytr, Xva, va.label.to_numpy(), cfg["model"]["C_grid"], cfg["seed"])
    t2 = time.time()
    pred, _ = M.predict(m, Xva)
    met = summarize(va.label, pred) | {"best_C": C, "C_scores": scores, "n_train": len(ytr), "n_features": Xtr.shape[1]}
    M.save(m, run / "model.joblib")
    (run / "config.json").write_text(json.dumps(cfg, indent=2))
    (run / "metrics_val.json").write_text(json.dumps(met, indent=2))
    (run / "timings.json").write_text(json.dumps({"features_s": t1 - t0, "fit_select_s": t2 - t1,
                                                     "peak_rss_mb_self": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
                                                     "peak_rss_mb_workers": resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1024}, indent=2))
    (run / "env.txt").write_text(f"{datetime.now().isoformat()}\n{platform.platform()}\n{platform.python_version()}\n"
                                 f"config_hash={cfg_hash(cfg)}\n")
    print(f"{cfg['name']}: C={C} acc={met['accuracy']:.4f} f1_macro={met['f1_macro']:.4f} "
          f"(features {t1-t0:.0f}s, fit {t2-t1:.0f}s)")


if __name__ == "__main__":
    main()
