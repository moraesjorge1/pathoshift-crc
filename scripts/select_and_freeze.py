"""INV-02 / spec D5: congela a configuração ANTES de qualquer predição em robustness.csv.

Critério (declarado em configs/common.yaml em 06/12): hiperparâmetro C escolhido pelo F1-macro da validação
limpa dentro de cada config; a configuração entregue é a proposta a priori (E3). As demais são ablações.
"""
import hashlib
import json
from datetime import datetime

import _common  # noqa: F401
from _common import ROOT

from pathoshift.config import load_config

CONFIGS = ["e0_baseline", "e1_reinhard", "e2_augment", "e3_reinhard_augment"]


def main():
    frozen = ROOT / "outputs/FROZEN_CHOICE.md"
    if frozen.exists():
        raise SystemExit(f"{frozen} já existe; congelamento é feito uma única vez.")
    common = load_config(ROOT / "configs/common.yaml")
    choice = common["selection"]["proposal_a_priori"]
    rows = []
    for name in CONFIGS:
        m = json.loads((ROOT / f"outputs/runs/{name}/metrics_val.json").read_text())
        h = hashlib.sha256((ROOT / f"configs/{name}.yaml").read_bytes()).hexdigest()[:12]
        mh = hashlib.sha256((ROOT / f"outputs/runs/{name}/model.joblib").read_bytes()).hexdigest()[:12]
        rows.append(f"| {name} | {m['best_C']} | {m['accuracy']:.4f} | {m['f1_macro']:.4f} | {h} | {mh} |")
    text = f"""# FROZEN_CHOICE

- Data/hora: {datetime.now().astimezone().isoformat(timespec='seconds')}
- Configuração escolhida: **{choice}**
- Critério: `{common['selection']['criterion']}`. C escolhido pelo F1-macro da validação limpa em cada config;
  configuração final = proposta declarada a priori (spec D5). Nenhum resultado de `robustness.csv` foi visto antes deste arquivo.

| config | C | acc (val) | F1-macro (val) | sha256 config | sha256 modelo |
|---|---|---|---|---|---|
""" + "\n".join(rows) + "\n"
    frozen.write_text(text)
    print(text)


if __name__ == "__main__":
    main()
