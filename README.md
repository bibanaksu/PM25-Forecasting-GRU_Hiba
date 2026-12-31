# PM2.5 Forecasting with GRU

Master 1 mini project: daily surface PM2.5 forecasting (one day ahead, µg/m³) with a GRU, compared with Ridge, persistence and training-mean baselines.

## Dataset

Air Quality – Mediterranean Basin (2016–2026):
https://www.kaggle.com/datasets/sarahameziane/air-quality-mediterranean-basin-20162026/

The shared cleaned file is `data/processed/shared_cleaned_dataset.csv`.

## Project structure

| Folder | Content |
|---|---|
| `data/` | Raw and processed data |
| `folds/` | Saved temporal, spatial and random folds |
| `notebooks/` | Exploration notebooks (Part 1) |
| `scripts/` | Data preparation and EDA (Part 1) |
| `src/part02/` | GRU tuning, training and evaluation |
| `Results/` | Result CSV files used in the reports |

## Installation

Python 3.12 is required. Run all commands from the project root.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Reproducing the experiments

```bash
python scripts/run_eda.py        # 1. cleaning, EDA, shared dataset
python src/part02/prepare.py     # 2. spatial folds grouped by site
python src/part02/tune.py 30     # 3. hyperparameter search, 30 trials per temporal fold
python src/part02/run.py         # 4. training (resumes finished jobs)
python src/part02/eda.py         # 5. exploratory result files
python src/part02/evaluate.py    # 6. metrics, statistics, ablation, explainability
```

Intermediate files (models, Optuna database, job outputs) are written to `work/`.
New results are written to `results/A3/`.

## Reproducibility

- The main random seed is 42.
- All models are compared on the folds saved in `folds/`.
- Preprocessing is fitted on training data only.
- The 2025–2026 test period is not used for tuning.

## Data license

To be checked on the dataset page before redistribution.
