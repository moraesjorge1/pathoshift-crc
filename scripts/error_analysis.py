"""FR-21–23: matrizes de confusão, acertos/erros confiantes, pares limpo→perturbado, F1 por perturbação."""
import json

import _common  # noqa: F401
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from _common import ROOT

from pathoshift import viz
from pathoshift.data import CLASSES, load_manifest, read_image
from pathoshift.perturb import PERTURBATIONS, perturb_row

FIG = ROOT / "report/figures"
CHOICE, BASE = "e3_reinhard_augment", "e0_baseline"
NAMES = {"e0_baseline": "E0 baseline", "e1_reinhard": "E1 Reinhard", "e2_augment": "E2 aumentação",
         "e3_reinhard_augment": "E3 Reinhard+aum."}
PT = {"brightness_contrast": "brilho/contraste", "jpeg": "JPEG q=35", "gaussian_blur": "desfoque σ=1,2",
      "gaussian_noise": "ruído σ=12"}


def preds(cfg, split, df):
    p = pd.read_csv(ROOT / f"outputs/runs/{cfg}/predictions_{split}.csv", dtype={"image_id": str})
    return df.merge(p, on="image_id")


def confusion(ax, m, title):
    m = np.asarray(m, float)
    n = m / m.sum(1, keepdims=True)
    ax.imshow(n, cmap=plt.matplotlib.colors.LinearSegmentedColormap.from_list(
        "b", ["#ffffff", "#9dc8f7", "#257de0", "#0e3d7e"]), vmin=0, vmax=1)
    for i in range(9):
        for j in range(9):
            if m[i, j]:
                ax.text(j, i, int(m[i, j]), ha="center", va="center", fontsize=5.5,
                        color="#ffffff" if n[i, j] > 0.55 else viz.INK)
    ax.set_xticks(range(9), CLASSES, rotation=90)
    ax.set_yticks(range(9), CLASSES)
    ax.set_xlabel("previsto")
    ax.set_ylabel("real")
    ax.grid(False)
    ax.set_title(title, loc="left")


def main():
    viz.style()
    va, rb = load_manifest("validation"), load_manifest("robustness")
    full = json.loads((ROOT / "outputs/results_full.json").read_text())
    table = pd.read_csv(ROOT / "outputs/results_table.csv", index_col=0)

    # 1) matrizes de confusão: baseline e escolhida, validação e robustez
    fig, axes = plt.subplots(1, 4, figsize=(11, 3))
    for ax, (c, s) in zip(axes, [(BASE, "validation"), (BASE, "robustness"), (CHOICE, "validation"), (CHOICE, "robustness")]):
        m = full[f"{c}|{s}"]
        confusion(ax, m["confusion_matrix"], f"{NAMES[c]} · {'val' if s == 'validation' else 'rob'}\nF1={m['f1_macro']:.3f}")
    fig.tight_layout()
    fig.savefig(FIG / "confusion_matrices.png")

    # 2) F1 por perturbação × config (pequenos múltiplos, barras horizontais)
    cols = ["f1_val"] + [f"f1_{p}" for p in PERTURBATIONS]
    labels = ["validação limpa"] + [PT[p] for p in PERTURBATIONS]
    fig, axes = plt.subplots(1, len(cols), figsize=(10, 1.9), sharey=True)
    for ax, col, lab in zip(axes, cols, labels):
        v = table[col]
        ax.barh(range(4), v, color=[viz.BLUE if c == CHOICE else viz.BLUE_LIGHT for c in table.index], height=0.6)
        for i, x in enumerate(v):
            ax.text(x - 0.02, i, f"{x:.2f}", va="center", ha="right", fontsize=7,
                    color="#ffffff" if table.index[i] == CHOICE else viz.INK)
        ax.set_xlim(0, 1)
        ax.set_title(lab, loc="left")
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(range(4), [NAMES[c] for c in table.index])
    axes[0].invert_yaxis()
    fig.supxlabel("F1-macro", color=viz.INK2, fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "f1_by_perturbation.png")

    # 3) grade de acertos/erros mais confiantes da escolhida (validação): 9 classes × (3 acertos + 3 erros)
    pv = preds(CHOICE, "validation", va)
    imgs, titles = [], []
    for c in CLASSES:
        sub = pv[pv.label == c].sort_values("confidence", ascending=False)
        ok, err = sub[sub.predicted_label == c].head(3), sub[sub.predicted_label != c].head(3)
        for _, r in ok.iterrows():
            imgs.append(read_image(r.image_path)); titles.append(f"✓ {c} {r.confidence:.2f}")
        for _, r in err.iterrows():
            imgs.append(read_image(r.image_path)); titles.append(f"✗ {c}→{r.predicted_label} {r.confidence:.2f}")
        while len(imgs) % 6:
            imgs.append(np.full((224, 224, 3), 255, np.uint8)); titles.append("")
    viz.tile_grid(imgs, titles, ncols=6, size=1.05).savefig(FIG / "errors_grid.png")

    # 4) pares limpo→perturbado: E0 erra após perturbar, E3 acerta (2 por tipo); e casos em que E3 também erra
    p0c, p0r = preds(BASE, "validation", va), preds(BASE, "robustness", rb)
    p3r = preds(CHOICE, "robustness", rb)
    m = rb.merge(p0c[["image_id", "predicted_label"]].rename(columns={"image_id": "source_image_id", "predicted_label": "e0_clean"}),
                 on="source_image_id").merge(p0r[["image_id", "predicted_label"]].rename(columns={"predicted_label": "e0_rob"}), on="image_id") \
          .merge(p3r[["image_id", "predicted_label"]].rename(columns={"predicted_label": "e3_rob"}), on="image_id")
    imgs, titles = [], []
    for p in PERTURBATIONS:
        s = m[(m.perturbation == p) & (m.e0_clean == m.label) & (m.e0_rob != m.label)]
        pick = pd.concat([s[s.e3_rob == s.label].sample(2, random_state=0), s[s.e3_rob != s.label].head(1)])
        for _, r in pick.iterrows():
            imgs += [read_image(r.source_image_path), perturb_row(r, read_image)]
            titles += [f"{r.label} limpo · E0 ✓", f"{PT[p]}\nE0→{r.e0_rob}  E3→{r.e3_rob}"]
    viz.tile_grid(imgs, titles, ncols=6, size=1.15).savefig(FIG / "clean_vs_perturbed_pairs.png")

    # 5) top confusões e transições de E0 sob perturbação
    def top_pairs(cm, k=5):
        cm = np.asarray(cm)
        pairs = [(CLASSES[i], CLASSES[j], int(cm[i, j])) for i in range(9) for j in range(9) if i != j]
        return sorted(pairs, key=lambda x: -x[2])[:k]
    summary = {f"{c}|{s}": top_pairs(full[f"{c}|{s}"]["confusion_matrix"]) for c in (BASE, CHOICE)
               for s in ("validation", "robustness")}
    summary["e0_rob_pred_distribution_by_perturbation"] = {
        p: m[m.perturbation == p].e0_rob.value_counts().head(3).to_dict() for p in PERTURBATIONS}
    summary["e3_rob_pred_distribution_by_perturbation"] = {
        p: m[m.perturbation == p].e3_rob.value_counts().head(3).to_dict() for p in PERTURBATIONS}
    summary["n_flipped_e0_vs_e3"] = {p: {"e0_clean_ok_rob_wrong": int(((m.perturbation == p) & (m.e0_clean == m.label) & (m.e0_rob != m.label)).sum()),
                                          "e3_rob_wrong": int(((m.perturbation == p) & (m.e3_rob != m.label)).sum())} for p in PERTURBATIONS}
    (ROOT / "outputs/error_summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
