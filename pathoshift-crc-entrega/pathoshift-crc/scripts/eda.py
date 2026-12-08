"""FR-05–07: distribuição, exemplos por classe, cor (LAB/HSV), foco (Laplaciano, etapa 1) e fração de fundo."""
import argparse
import json

import _common  # noqa: F401
import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from _common import ROOT
from joblib import Parallel, delayed
from skimage.color import rgb2hsv, rgb2lab

from pathoshift import viz
from pathoshift.data import CLASSES, load_manifest, read_image

L_THR, S_THR = 85, 0.08  # candidato a máscara de fundo: L* > 85 e saturação < 0.08


def stats(path, root):
    img = read_image(path, root)
    lab, hsv = rgb2lab(img), rgb2hsv(img)
    bg = (lab[..., 0] > L_THR) & (hsv[..., 1] < S_THR)
    tissue = ~bg
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    t = lab[tissue] if tissue.any() else lab.reshape(-1, 3)
    return {"shape": "x".join(map(str, img.shape)), "dtype": str(img.dtype),
            "L": t[:, 0].mean(), "a": t[:, 1].mean(), "b": t[:, 2].mean(), "L_std": t[:, 0].std(),
            "sat": hsv[..., 1][tissue].mean() if tissue.any() else 0.0,
            "lap_var": cv2.Laplacian(gray, cv2.CV_64F).var(), "bg_frac": bg.mean()}


def strip(ax, df, col, title, log=False, vline=None):
    for i, c in enumerate(CLASSES):
        v = df.loc[df.label == c, col].to_numpy()
        y = i + np.random.default_rng(i).uniform(-0.28, 0.28, len(v))
        ax.scatter(v, y, s=1.5, color=viz.BLUE_LIGHT, alpha=0.5, linewidths=0, rasterized=True)
        q1, med, q3 = np.percentile(v, [25, 50, 75])
        ax.plot([q1, q3], [i, i], color=viz.BLUE, lw=3, solid_capstyle="round")
        ax.plot(med, i, "o", ms=4, color=viz.INK)
    ax.set_yticks(range(len(CLASSES)), CLASSES)
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.set_title(title, loc="left")
    if log:
        ax.set_xscale("log")
    if vline is not None:
        ax.axvline(vline, color=viz.ORANGE, lw=1, ls="--")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root")
    a = ap.parse_args()
    viz.style()
    out = ROOT / "report/figures"
    out.mkdir(parents=True, exist_ok=True)
    tr, va = load_manifest("train", a.data_root), load_manifest("validation", a.data_root)
    df = pd.concat([tr, va], ignore_index=True)
    s = pd.DataFrame(Parallel(n_jobs=4, batch_size=64)(delayed(stats)(p, a.data_root) for p in df.image_path))
    df = pd.concat([df, s], axis=1)
    df.drop(columns=["image_id"]).to_csv(ROOT / "outputs/eda_stats.csv", index=False)

    # FR-05
    summary = {
        "counts": df.groupby(["split", "label"]).size().unstack(0).to_dict(),
        "shapes": df["shape"].value_counts().to_dict(), "dtypes": df["dtype"].value_counts().to_dict(),
        "frac_low_tissue(<5%)_by_class": df.assign(low=df.bg_frac > 0.95).groupby("label").low.mean().round(3).to_dict(),
        "median_by_class": df.groupby("label")[["L", "a", "b", "sat", "lap_var", "bg_frac"]].median().round(2).to_dict("index"),
        "within_class_std_L_a_b": df.groupby("label")[["L", "a", "b"]].std().round(2).to_dict("index"),
        "lap_var_p5_p50": [float(df.lap_var.quantile(.05)), float(df.lap_var.median())],
    }
    (ROOT / "outputs/eda_summary.json").write_text(json.dumps(summary, indent=2, default=float))

    # FR-06: exemplos por classe (6 por classe, do treino)
    imgs, rows = [], []
    for c in CLASSES:
        for p in tr[tr.label == c].sample(6, random_state=0).image_path:
            imgs.append(read_image(p, a.data_root))
        rows.append(c)
    viz.tile_grid(imgs, ncols=6, size=0.95, row_labels=rows).savefig(out / "eda_examples.png")

    # FR-07a: cor do tecido por classe (média LAB por imagem)
    fig, axes = plt.subplots(1, 4, figsize=(7.2, 2.6), sharey=True)
    strip(axes[0], df, "L", "L* (luminosidade)")
    strip(axes[1], df, "a", "a* (verde→magenta)")
    strip(axes[2], df, "b", "b* (azul→amarelo)")
    strip(axes[3], df, "sat", "Saturação HSV")
    fig.suptitle("Cor média do tecido por imagem; barra = IQR, ponto = mediana", x=0.01, ha="left", color=viz.INK2)
    fig.tight_layout()
    fig.savefig(out / "eda_color.png")

    # FR-07b: foco e fundo
    fig, axes = plt.subplots(1, 2, figsize=(6, 2.6), sharey=True)
    strip(axes[0], df, "lap_var", "Foco: variância do Laplaciano (log)", log=True)
    strip(axes[1], df, "bg_frac", f"Fração de fundo (L*>{L_THR}, S<{S_THR})", vline=0.95)
    fig.tight_layout()
    fig.savefig(out / "eda_quality.png")

    # Variação de cor dentro de uma classe: tiles de TUM com a* mínimo/mediano/máximo
    t = df[df.label == "TUM"].sort_values("a")
    pick = [t.iloc[int(q * (len(t) - 1))] for q in (0, .1, .5, .9, 1)]
    viz.tile_grid([read_image(r.image_path, a.data_root) for r in pick],
                  titles=[f"a*={r.a:.0f}, b*={r.b:.0f}" for r in pick], ncols=5, size=1.2).savefig(
        out / "eda_tum_color_range.png")
    print(json.dumps(summary["frac_low_tissue(<5%)_by_class"]), summary["lap_var_p5_p50"])
    print(df.groupby("label")[["L", "a", "b", "sat", "lap_var", "bg_frac"]].median().round(2))
    print(df.groupby("label")[["L", "a", "b"]].std().round(2))


if __name__ == "__main__":
    main()
