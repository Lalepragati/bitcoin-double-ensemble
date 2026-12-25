"""Implementation of the double-ensemble model."""

import os
import numpy as np
import pandas as pd

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import TimeSeriesSplit
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    log_loss
)

from xgboost import XGBClassifier


# --------------------------------------------------
# 1. CONFIGURATION
# --------------------------------------------------

DATA_PATH = "data/processed/bitcoin_features.csv"


    
FEATURES = [
    "return_lag_1",
    "return_lag_2",
    "return_lag_3",
    "return_lag_5",
    "return_lag_7",
    "return_lag_14",

    "sma_ratio_7",
    "sma_ratio_14",
    "sma_ratio_30",
    "sma_ratio_50",

    "ema_ratio",
    "rsi_14",
    "macd_ratio",
    "macd_histogram",

    "volatility_7",
    "volatility_14",
    "volatility_30",
    "annualized_volatility_30",

    "momentum_7",
    "momentum_14",
    "momentum_30",

    "volume_change",
    "log_volume"
]
RANDOM_STATE = 42


def make_xgb():
    return XGBClassifier(
        n_estimators=200,
        max_depth=3,
        learning_rate=0.03,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=1,
        eval_metric="logloss",
        random_state=RANDOM_STATE,
        n_jobs=-1
    )


# --------------------------------------------------
# 2. DOUBLE-ENSEMBLE FITTING FUNCTION
# --------------------------------------------------

def fit_double_ensemble(X_train, y_train):

    # Fit imputer only on this training fold
    imputer = SimpleImputer(strategy="median")
    X_clean = pd.DataFrame(
        imputer.fit_transform(X_train),
        columns=FEATURES,
        index=X_train.index
    )

    # Chronological internal split
    calibration_end = int(len(X_clean) * 0.70)

    X_cal = X_clean.iloc[:calibration_end]
    y_cal = y_train.iloc[:calibration_end]

    X_score = X_clean.iloc[calibration_end:]
    y_score = y_train.iloc[calibration_end:]

    # Feature selection model
    selector = make_xgb()
    selector.fit(X_cal, y_cal)

    # Select features using later training observations
    try:
        importance = permutation_importance(
            selector,
            X_score,
            y_score,
            scoring="roc_auc",
            n_repeats=5,
            random_state=RANDOM_STATE,
            n_jobs=-1
        )

        importance_df = pd.DataFrame({
            "feature": FEATURES,
            "importance": importance.importances_mean
        }).sort_values("importance", ascending=False)

        selected_features = importance_df.head(12)["feature"].tolist()

    except ValueError:
        # Fallback if the scoring segment contains only one class
        importance_df = pd.DataFrame({
            "feature": FEATURES,
            "importance": selector.feature_importances_
        }).sort_values("importance", ascending=False)

        selected_features = importance_df.head(12)["feature"].tolist()

    # Learning trajectory and sample weighting
    checkpoints = [50, 100, 150, 200]
    losses = []

    for n in checkpoints:
        trajectory_model = XGBClassifier(
            n_estimators=n,
            max_depth=3,
            learning_rate=0.03,
            subsample=0.8,
            colsample_bytree=0.8,
            eval_metric="logloss",
            random_state=RANDOM_STATE,
            n_jobs=-1
        )

        trajectory_model.fit(X_cal, y_cal)

        probabilities = trajectory_model.predict_proba(X_score)[:, 1]

        losses.append(
            log_loss(
                y_score,
                probabilities,
                labels=[0, 1]
            )
        )

    # Difficulty-based weights for the scoring segment
    sample_weights = np.ones(len(X_clean))

    average_loss = np.mean(losses)
    difficulty = np.clip(
        average_loss / max(np.mean(average_loss), 1e-8),
        0.5,
        2.0
    )

    # Use per-sample loss from the final trajectory checkpoint
    final_trajectory = XGBClassifier(
        n_estimators=200,
        max_depth=3,
        learning_rate=0.03,
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric="logloss",
        random_state=RANDOM_STATE,
        n_jobs=-1
    )
    final_trajectory.fit(X_cal, y_cal)

    score_probabilities = np.clip(
        final_trajectory.predict_proba(X_score)[:, 1],
        1e-6,
        1 - 1e-6
    )

    individual_losses = -(
        y_score.to_numpy() * np.log(score_probabilities)
        + (1 - y_score.to_numpy()) * np.log(1 - score_probabilities)
    )

    sample_weights[calibration_end:] = np.clip(
        individual_losses / max(np.mean(individual_losses), 1e-8),
        0.5,
        2.0
    )

    sample_weights = sample_weights / np.mean(sample_weights)

    # Train final Double-Ensemble model
    model = make_xgb()
    model.fit(
        X_clean[selected_features],
        y_train,
        sample_weight=sample_weights
    )

    return imputer, selected_features, model


# --------------------------------------------------
# 3. TRAIN BASE MODELS
# --------------------------------------------------

def fit_base_models(X_train, y_train):

    imputer = SimpleImputer(strategy="median")

    X_clean = pd.DataFrame(
        imputer.fit_transform(X_train),
        columns=FEATURES,
        index=X_train.index
    )

    # Logistic Regression
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_clean)

    lr = LogisticRegression(
        max_iter=2000,
        class_weight="balanced",
        random_state=RANDOM_STATE
    )
    lr.fit(X_scaled, y_train)

    # Random Forest
    rf = RandomForestClassifier(
        n_estimators=300,
        max_depth=6,
        min_samples_leaf=10,
        max_features="sqrt",
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=-1
    )
    rf.fit(X_clean, y_train)

    # XGBoost
    xgb = make_xgb()
    xgb.fit(X_clean, y_train)

    # Double-Ensemble
    de_imputer, de_features, de_model = fit_double_ensemble(
        X_train, y_train
    )

    return {
        "imputer": imputer,
        "scaler": scaler,
        "lr": lr,
        "rf": rf,
        "xgb": xgb,
        "de_imputer": de_imputer,
        "de_features": de_features,
        "de": de_model
    }


def predict_base_models(models, X):

    X_clean = pd.DataFrame(
        models["imputer"].transform(X),
        columns=FEATURES,
        index=X.index
    )

    lr_prob = models["lr"].predict_proba(
        models["scaler"].transform(X_clean)
    )[:, 1]

    rf_prob = models["rf"].predict_proba(X_clean)[:, 1]

    xgb_prob = models["xgb"].predict_proba(X_clean)[:, 1]

    de_clean = pd.DataFrame(
        models["de_imputer"].transform(X),
        columns=FEATURES,
        index=X.index
    )

    de_prob = models["de"].predict_proba(
        de_clean[models["de_features"]]
    )[:, 1]

    return np.column_stack([
        lr_prob, rf_prob, xgb_prob, de_prob
    ])


# --------------------------------------------------
# 4. LOAD DATA AND CHRONOLOGICAL SPLIT
# --------------------------------------------------

df = pd.read_csv(DATA_PATH)

X = df[FEATURES]
y = df["target"].astype(int)

train_end = int(len(df) * 0.70)
val_end = int(len(df) * 0.85)

X_train = X.iloc[:train_end]
y_train = y.iloc[:train_end]

X_val = X.iloc[train_end:val_end]
y_val = y.iloc[train_end:val_end]

print("Training rows:", len(X_train))
print("Validation rows:", len(X_val))


# --------------------------------------------------
# 5. GENERATE CHRONOLOGICAL OOF PREDICTIONS
# --------------------------------------------------

tscv = TimeSeriesSplit(n_splits=5)

oof_predictions = np.full((len(X_train), 4), np.nan)

for fold, (train_idx, valid_idx) in enumerate(
    tscv.split(X_train), start=1
):

    print(f"\nProcessing fold {fold}/5")

    X_fold_train = X_train.iloc[train_idx]
    y_fold_train = y_train.iloc[train_idx]

    X_fold_valid = X_train.iloc[valid_idx]

    models = fit_base_models(
        X_fold_train,
        y_fold_train
    )

    probabilities = predict_base_models(
        models,
        X_fold_valid
    )

    oof_predictions[valid_idx] = probabilities

# Keep only rows that received out-of-fold predictions
valid_oof = ~np.isnan(oof_predictions).any(axis=1)

meta_X = oof_predictions[valid_oof]
meta_y = y_train.to_numpy()[valid_oof]


# --------------------------------------------------
# 6. TRAIN META-LEARNER
# --------------------------------------------------

meta_model = LogisticRegression(
    max_iter=2000,
    class_weight="balanced",
    random_state=RANDOM_STATE
)

meta_model.fit(meta_X, meta_y)

print("\nMeta-learner training completed.")


# --------------------------------------------------
# 7. REFIT BASE MODELS AND PREDICT VALIDATION
# --------------------------------------------------

final_base_models = fit_base_models(
    X_train,
    y_train
)

val_base_predictions = predict_base_models(
    final_base_models,
    X_val
)

stacking_probabilities = meta_model.predict_proba(
    val_base_predictions
)[:, 1]

stacking_predictions = (
    stacking_probabilities >= 0.5
).astype(int)


# --------------------------------------------------
# 8. EVALUATION
# --------------------------------------------------

results = {
    "model": "Stacking Ensemble",
    "accuracy": accuracy_score(y_val, stacking_predictions),
    "precision": precision_score(
        y_val, stacking_predictions, zero_division=0
    ),
    "recall": recall_score(
        y_val, stacking_predictions, zero_division=0
    ),
    "f1_score": f1_score(
        y_val, stacking_predictions, zero_division=0
    ),
    "roc_auc": roc_auc_score(
        y_val, stacking_probabilities
    )
}

print("\nSTACKING ENSEMBLE RESULTS")
for metric, value in results.items():
    if isinstance(value, (float, np.floating)):
        print(f"{metric}: {value:.4f}")
    else:
        print(f"{metric}: {value}")

os.makedirs("results/metrics", exist_ok=True)

pd.DataFrame([results]).to_csv(
    "results/metrics/stacking_ensemble_results.csv",
    index=False
)

pd.DataFrame(
    val_base_predictions,
    columns=[
        "logistic_regression",
        "random_forest",
        "xgboost",
        "double_ensemble"
    ]
).to_csv(
    "results/metrics/stacking_base_predictions.csv",
    index=False
)

print("\nResults saved successfully.")

"""

Expected output files
results/metrics/

stacking_ensemble_results.csv

stacking_base_predictions.csv

"""

"""
python src/stacking_ensemble.py
Training rows: 2261
Validation rows: 485

Processing fold 1/5

Processing fold 2/5

Processing fold 3/5

Processing fold 4/5

Processing fold 5/5

Meta-learner training completed.

STACKING ENSEMBLE RESULTS
model: Stacking Ensemble
accuracy: 0.4701
precision: 0.4825
recall: 0.7336
f1_score: 0.5821
roc_auc: 0.4606

"""