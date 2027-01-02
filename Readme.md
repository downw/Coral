# CORAL

[Uncertainty-Aware Regulation of Exposure Concentration in Recommender Systems](https://proceedings.mlr.press/v306/bisht26a.html) · ICML 2026

## Setup

Use Python 3.11 and run commands from the repository root.

```bash
python -m pip install -r requirements.txt
```

## Data

Place the raw files in the corresponding directory and run the command for your dataset.

| Directory | Files |
| --- | --- |
| `datasets/ML1m/` | `movies.dat`, `ratings.dat` |
| `datasets/Amazon/` | `All_Amazon_Review_5.json.gz`, `All_Amazon_Meta.json.gz` |
| `datasets/Steam/` | `steam.json`, `steam_games.json` |

```bash
(cd datasets/ML1m && python processing_ML1m.py --include-title)
(cd datasets/Amazon && python processing_Amazon.py --include-title)
(cd datasets/Steam && python processing_Steam.py --include-title)
```

## Training and evaluation

Choose `ML1m`, `Amazon` or `Steam` and either `SASRec` or `BERT4Rec`.

```bash
python src/static_offline/main.py --dataset ML1m --backbone SASRec --grid
```

## Simulation

Train the same backbone on the selected dataset first. Simulation requires access to `google/gemma-3-12b-it`.

```bash
python src/model4Sim/run_sim.py --dataset ML1m --backbone SASRec
```
