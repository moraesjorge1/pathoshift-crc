"""T14: tabela val × robustez, ΔF1, F1 por perturbação e por classe; confere com o avaliador oficial."""
import json
import subprocess

import _common  # noqa: F401
import pandas as pd
from _common import ROOT

from pathoshift.data import CLASSES, data_root, load_manifest
from pathoshift.metrics import by_group, summarize

CONFIGS = ["e0_baseline", "e1_reinhard", "e2_augment", "e3_reinhard_augment"]


def official(split, pred):
    out = ROOT / f"outputs/eval/{pred.parent.name}_{split}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["node", str(data_root() / "evaluate_pathoshift_crc.mjs"), "--manifest",
                    str(data_root() / f"manifests/{split}.csv"), "--predictions", str(pred), "--output", str(out)],
                   check=True, capture_output=True)
    return json.loads(out.read_text())


def main():
    man = {s: load_manifest(s) for s in ("validation", "robustness")}
    rows, per_class, res = [], [], {}
    for c in CONFIGS:
        r = {"config": c}
        for s, df in man.items():
            p = pd.read_csv(ROOT / f"outputs/runs/{c}/predictions_{s}.csv", dtype=str).set_index("image_id").loc[df.image_id]
            m = summarize(df.label.to_numpy(), p.predicted_label.to_numpy())
            o = official(s, ROOT / f"outputs/runs/{c}/predictions_{s}.csv")
            assert abs(o["f1_macro"] - m["f1_macro"]) < 1e-9 and abs(o["accuracy"] - m["accuracy"]) < 1e-9
            tag = "val" if s == "validation" else "rob"
            r[f"acc_{tag}"], r[f"f1_{tag}"] = m["accuracy"], m["f1_macro"]
            res[(c, s)] = m
            for k in CLASSES:
                per_class.append({"config": c, "split": tag, "class": k, "f1": m["by_class"][k]["f1"]})
            if s == "robustness":
                r |= {f"f1_{k}": v for k, v in by_group(df.label, p.predicted_label, df.perturbation).items()}
        r["delta_f1"] = r["f1_val"] - r["f1_rob"]
        rows.append(r)
    t = pd.DataFrame(rows).set_index("config")
    t.to_csv(ROOT / "outputs/results_table.csv")
    pc = pd.DataFrame(per_class).pivot_table(index="class", columns=["split", "config"], values="f1")
    pc.to_csv(ROOT / "outputs/results_per_class.csv")
    (ROOT / "outputs/results_full.json").write_text(json.dumps({f"{c}|{s}": m for (c, s), m in res.items()}, indent=1))
    pd.set_option("display.width", 200)
    print(t.round(4).T)
    print(pc.round(3))
    print("conferência com avaliador oficial: OK (8 CSVs)")


if __name__ == "__main__":
    main()
