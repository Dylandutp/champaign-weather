# Champaign Weather Forecast

This project predicts daily mean temperature (°F) and weather (dry, rainy, or snowy) in Champaign, Illinois, one or two days ahead.

## Setup

Use Python 3.10 in a virtual environment. Run all commands from the repository root.

```sh
python -m pip install -r requirements.txt
```

## Prepare data and train

```sh
python preprocess.py
python train.py
```

The first command downloads observations from the Iowa Environmental Mesonet (IEM) and builds daily features and labels in `input/processed/`. The first run requires internet access. To reuse the downloaded archives, run `python preprocess.py --cached`.

Training uses expanding-window validation over 2023–2025 to select a model for each task and forecast horizon.

| Task | Models compared | Selection criterion |
| --- | --- | --- |
| Temperature | Linear regression and random forest | Lowest mean absolute error (°F) |
| Weather | Logistic regression and random forest | Highest macro-F1 |

The script refits the models on eligible 2006–2025 data and saves them to `output/models/model.joblib`. Validation scores are in `output/metrics/validation.csv`.

## Test

```sh
python test.py
```

The test covers January 1 through November 29, 2026. It writes scores to `output/metrics/test_summary.json` and daily predictions and observations to `output/predictions/test_predictions.csv`.

Training and testing automatically save charts in `output/figures/` with `val_` and `test_` prefixes.
