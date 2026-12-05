# Predicting League of Legends Match Outcomes Using Machine Learning

CSCI 5750 — Introduction to Machine Learning  
Ricky Truong

## Overview

This project investigates whether the champions selected by both teams before a ranked League of Legends match can predict its winner. It compares a majority-class baseline, logistic regression, and random forest, then examines additional draft features and temporal generalization.

## Dataset

Source: [League of Legends Ranked Matches](https://www.kaggle.com/datasets/paololol/league-of-legends-ranked-matches).

The original data contain 184,069 matches. Filtering for Ranked Solo/Duo (queue 420) and validating the participant records and outcome labels leaves 161,074 matches and 138 champion features. Champion picks use signed encoding: +1 for blue, −1 for red, and 0 for not selected. The target `blue_win` is 1 if blue wins and 0 otherwise.

Download the dataset from Kaggle if the raw files are not already present. Keep the following files in `data/` (do not unzip the individual compressed CSVs):

```text
data/
├── champs.csv
├── matches.csv.zip
├── participants.csv.zip
├── stats1.csv.zip
├── stats2.csv.zip
├── teambans.csv.zip
└── teamstats.csv.zip
```

The notebooks generate `data/intermediate/`, `data/processed/`, and `results/` automatically. Raw-data redistribution is subject to the dataset's license; the Kaggle source is the authoritative download location.

## Setup and reproducibility

From a WSL/Linux terminal:

```bash
git clone https://github.com/Kkori-n/LeagueOfLegends_Predictions.git
cd LeagueOfLegends_Predictions
python3 -m venv ~/.venvs/lol-ml
source ~/.venvs/lol-ml/bin/activate
python3 -m pip install -r requirements.txt
python3 -m ipykernel install --user --name lol-ml --display-name "Python (lol-ml)"
```

If the environment already exists, activate it instead of recreating it. Open the repository in VS Code, select the `Python (lol-ml)` kernel, and run `LeagueOfLegends_Final_Project.ipynb` from top to bottom with the working directory set to the repository root. The final report is included in that notebook. Alternatively, execute the eight development notebooks in order. Training the models, particularly random forest, takes longer than reading the exported results. A fixed random seed of 42 is used where applicable.

## Notebook organization

| Notebook | Purpose |
|---|---|
| `01_data_exploration.ipynb` | Inspect raw tables and export outcome labels |
| `02_data_preprocessing.ipynb` | Validate and merge data into match-level records |
| `03_feature_engineering.ipynb` | Encode champion selections |
| `04_baseline_and_logistic_regression.ipynb` | Establish the baseline, split data, and tune logistic regression |
| `05_random_forest.ipynb` | Tune and evaluate random forest on the same split |
| `06_additional_experiments.ipynb` | Compare bans, spells, and position-specific champion features |
| `07_chronological_evaluation.ipynb` | Test generalization to later matches using expanding-window validation |
| `08_results_and_analysis.ipynb` | Compare models, interpret coefficients, and discuss limitations |
| `LeagueOfLegends_Final_Project.ipynb` | Consolidated runnable submission notebook and final report |

## Evaluation and results

The initial experiments use a stratified 80/20 match-level train-test split and five-fold cross-validation on training data. The chronological experiment uses earlier matches for training and later matches for testing, with expanding-window validation. Accuracy is the primary metric; precision, recall, F1 and confusion matrices are also examined.

| Model | Random test accuracy | Chronological test accuracy |
|---|---:|---:|
| Majority baseline | 51.46% | 51.72% |
| Logistic regression (picks) | 54.71% | 54.54% |
| Random forest (picks) | 53.69% | 53.65% |
| Logistic regression (picks + spells) | 55.09% | 54.47% |
| Logistic regression (all features; exploratory) | 56.98% | 56.49% |

Champion selections provide modest predictive information. Logistic regression outperformed the tested random forest configurations on picks alone. Summoner spells offered a small improvement under the random split, but the improvement did not persist under chronological evaluation. Position-specific features improved accuracy further; however, their pre-game availability is unverified, so those results remain exploratory.

## Limitations

- The dataset lacks player skill, champion mastery, communication and in-game execution as pre-game predictors.
- Recorded roles and positions may be calculated from gameplay; they are excluded from the primary pre-game models.
- Historical patch changes and the concentration of the chronological test in patch 7.10 limit conclusions about unseen patches and modern gameplay.
- Hyperparameter searches are limited, and the chronological experiment reuses configurations selected on the same historical dataset.

The exported CSVs in `results/` contain metrics, validation results, predictions, and model interpretation data. Git commit history documents the development process.
