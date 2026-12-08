"""Grade antes/depois: Reinhard (por classe) e aumentação (cópias de um mesmo tile)."""
import _common  # noqa: F401
from _common import ROOT

from pathoshift import viz
from pathoshift.augment import augment
from pathoshift.config import load_config
from pathoshift.data import CLASSES, load_manifest, read_image
from pathoshift.preprocess import load_target, reinhard

cfg = load_config(ROOT / "configs/e3_reinhard_augment.yaml")
p = {**cfg["preprocess"]["reinhard"], "target": load_target()}
tr = load_manifest("train")
imgs, titles = [], []
for c in CLASSES:
    for q in tr[tr.label == c].sample(2, random_state=3).image_path:
        im = read_image(q)
        imgs += [im, reinhard(im, p)]
        titles += [f"{c} original", f"{c} Reinhard"]
viz.tile_grid(imgs, titles, ncols=6, size=1.1).savefig(ROOT / "report/figures/reinhard_before_after.png")
src = read_image(tr[tr.label == "TUM"].image_path.iloc[5])
aug = [src] + [augment(src, cfg["augment"], cfg["seed"], i, 0) for i in range(11)]
viz.tile_grid(aug, ["original"] + [f"aug #{i}" for i in range(11)], ncols=6, size=1.1).savefig(
    ROOT / "report/figures/augment_examples.png")
print("ok")
