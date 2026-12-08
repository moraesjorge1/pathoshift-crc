"""FR-09: grade original vs. perturbada, 3 exemplos por tipo de perturbação."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from pathoshift.data import load_manifest, read_image  # noqa: E402
from pathoshift.perturb import PERTURBATIONS, perturb_row  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="report/figures/perturbations_preview.png")
    ap.add_argument("--n", type=int, default=3)
    a = ap.parse_args()
    rb = load_manifest("robustness")
    fig, axes = plt.subplots(len(PERTURBATIONS), 2 * a.n, figsize=(2 * 2 * a.n, 2.2 * len(PERTURBATIONS)))
    for i, kind in enumerate(PERTURBATIONS):
        sub = rb[rb.perturbation == kind].sample(a.n, random_state=0)
        for j, (_, r) in enumerate(sub.iterrows()):
            src = read_image(r.source_image_path)
            for k, (im, tag) in enumerate([(src, "original"), (perturb_row(r, read_image), kind)]):
                ax = axes[i, 2 * j + k]
                ax.imshow(im)
                ax.set_title(f"{r.label} · {tag}\n{r.parameters if k else ''}", fontsize=7)
                ax.axis("off")
    fig.tight_layout()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out, dpi=110)
    print("salvo:", a.out)


if __name__ == "__main__":
    main()
