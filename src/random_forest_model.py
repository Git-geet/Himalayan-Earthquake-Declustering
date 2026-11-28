"""Module 6 - Random Forest classifier trained on the labelled synthetic catalogues.

The classifier is trained **only** on the labels that the ETAS simulation
produces (background = generation rank 1, triggered = generation rank >= 2).
The real catalogue is never used to create training labels.

Workflow
--------
1. Hyper-parameters are selected with a stratified k-fold grid search on a
   stratified subsample of the training events (bounded so that the search
   stays fast on a laptop).
2. The final forest is trained on all training events.
3. The model is evaluated on the 100 held-out testing catalogues, both pooled
   and per catalogue.
4. Model, feature names and all metrics are saved.
"""

from __future__ import annotations

import time

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold

from . import config
from .nnd_features import load_feature_file
from .utils import (
    MissingPrerequisite,
    format_seconds,
    load_json,
    print_section,
    print_table,
    save_json,
)

MODEL_PATH = config.MODELS_DIR / "random_forest_model.joblib"
FEATURE_NAMES_PATH = config.MODELS_DIR / "feature_names.json"
METADATA_PATH = config.MODELS_DIR / "model_metadata.json"
METRICS_PATH = config.RESULTS_DIR / "training_metrics.json"


def evaluate_predictions(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Compute the standard classification metrics (positive class = triggered)."""
    labels = [0, 1]
    matrix = confusion_matrix(y_true, y_pred, labels=labels)
    return {
        "n_events": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "confusion_matrix": matrix.astype(int).tolist(),
        "true_background": int(matrix[0, 0] + matrix[0, 1]),
        "true_triggered": int(matrix[1, 0] + matrix[1, 1]),
        "background_accuracy": float(matrix[0, 0] / max(matrix[0, 0] + matrix[0, 1], 1)),
        "triggered_accuracy": float(matrix[1, 1] / max(matrix[1, 0] + matrix[1, 1], 1)),
        "classification_report": classification_report(
            y_true, y_pred, labels=labels, output_dict=True, zero_division=0
        ),
    }


def _stratified_subsample(
    X: np.ndarray, y: np.ndarray, max_rows: int, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    """Take a smaller, class-balanced subsample for the hyper-parameter search."""
    if len(y) <= max_rows:
        return X, y
    rng = np.random.default_rng(seed)
    indices = []
    for label in np.unique(y):
        label_index = np.nonzero(y == label)[0]
        n_take = int(round(max_rows * label_index.size / len(y)))
        n_take = max(1, min(n_take, label_index.size))
        indices.append(rng.choice(label_index, size=n_take, replace=False))
    selected = np.concatenate(indices)
    rng.shuffle(selected)
    return X[selected], y[selected]


def _per_catalogue_scores(
    catalogue_ids: np.ndarray, y_true: np.ndarray, y_pred: np.ndarray
) -> dict:
    """Accuracy of the classifier inside every individual testing catalogue."""
    rows = []
    for catalogue_id in np.unique(catalogue_ids):
        mask = catalogue_ids == catalogue_id
        rows.append(
            {
                "catalogue_id": int(catalogue_id),
                "n_events": int(mask.sum()),
                "accuracy": float(accuracy_score(y_true[mask], y_pred[mask])),
                "background_accuracy": float(
                    accuracy_score(y_true[mask][y_true[mask] == 0], y_pred[mask][y_true[mask] == 0])
                )
                if np.any(y_true[mask] == 0)
                else float("nan"),
            }
        )
    frame = pd.DataFrame(rows)
    return {
        "n_catalogues": int(len(frame)),
        "mean_accuracy": float(frame["accuracy"].mean()),
        "std_accuracy": float(frame["accuracy"].std(ddof=1)) if len(frame) > 1 else 0.0,
        "min_accuracy": float(frame["accuracy"].min()),
        "max_accuracy": float(frame["accuracy"].max()),
        "mean_background_accuracy": float(frame["background_accuracy"].mean()),
        "per_catalogue": rows,
    }


def run_training() -> dict:
    """Menu option 7 - train and evaluate the Random Forest."""
    print_section("Module 6 - Random Forest classification")
    config.ensure_directories()

    train = load_feature_file("train")
    test = load_feature_file("test")
    feature_names = [str(name) for name in train["feature_names"]]

    X_train = np.asarray(train["X"], dtype=np.float64)
    y_train = np.asarray(train["y"], dtype=int)
    X_test = np.asarray(test["X"], dtype=np.float64)
    y_test = np.asarray(test["y"], dtype=int)
    catalogue_ids = np.asarray(test["catalogue_id"], dtype=int)

    print(
        f"Training events : {X_train.shape[0]}  "
        f"({X_train.shape[1]} features, {len(np.unique(train['catalogue_id']))} catalogues)"
    )
    print(f"Testing events  : {X_test.shape[0]}  ({len(np.unique(catalogue_ids))} catalogues)")
    print(f"Triggered fraction - training : {y_train.mean():.3f}")
    print(f"Triggered fraction - testing  : {y_test.mean():.3f}")

    if len(np.unique(y_train)) < 2:
        raise ValueError(
            "The training labels contain a single class only.  This happens when the "
            "fitted ETAS model produces almost no aftershocks; check the ETAS fit."
        )

    # ---------------- 1. hyper-parameter search --------------------------------
    print("\nSearching hyper-parameters with a stratified 3-fold cross-validation...")
    X_search, y_search = _stratified_subsample(
        X_train, y_train, config.RF_MAX_SEARCH_ROWS, config.RF_RANDOM_STATE
    )
    base_estimator = RandomForestClassifier(
        n_estimators=config.RF_SEARCH_N_ESTIMATORS,
        random_state=config.RF_RANDOM_STATE,
        n_jobs=-1,
        class_weight="balanced_subsample",
    )
    cross_validation = StratifiedKFold(
        n_splits=config.RF_CV_FOLDS, shuffle=True, random_state=config.RF_RANDOM_STATE
    )
    search = GridSearchCV(
        base_estimator,
        param_grid=config.RF_SEARCH_GRID,
        scoring="f1",
        cv=cross_validation,
        n_jobs=-1,
        refit=True,
        verbose=0,
    )
    started = time.time()
    search.fit(X_search, y_search)
    search_time = time.time() - started

    cv_rows = []
    for index, params in enumerate(search.cv_results_["params"]):
        cv_rows.append(
            {
                "params": {key: (None if value is None else value) for key, value in params.items()},
                "mean_f1": float(search.cv_results_["mean_test_score"][index]),
                "std_f1": float(search.cv_results_["std_test_score"][index]),
            }
        )
    print_table(
        ["max_features", "min_samples_leaf", "max_depth", "CV F1"],
        [
            (
                row["params"]["max_features"],
                row["params"]["min_samples_leaf"],
                row["params"]["max_depth"],
                f"{row['mean_f1']:.4f} +/- {row['std_f1']:.4f}",
            )
            for row in cv_rows
        ],
    )
    print(f"Best parameters : {search.best_params_}")

    # ---------------- 2. final model on all training events --------------------
    print("\nTraining the final forest on all training events...")
    started = time.time()
    model = RandomForestClassifier(
        n_estimators=config.RF_N_ESTIMATORS,
        random_state=config.RF_RANDOM_STATE,
        n_jobs=-1,
        class_weight="balanced_subsample",
        **{key: value for key, value in search.best_params_.items()},
    )
    model.fit(X_train, y_train)
    training_time = time.time() - started

    # ---------------- 3. evaluation -------------------------------------------
    train_predictions = model.predict(X_train)
    test_predictions = model.predict(X_test)

    train_metrics = evaluate_predictions(y_train, train_predictions)
    test_metrics = evaluate_predictions(y_test, test_predictions)
    per_catalogue = _per_catalogue_scores(catalogue_ids, y_test, test_predictions)

    importance = model.feature_importances_
    importance_rows = sorted(
        ({"feature": name, "importance": float(value)} for name, value in zip(feature_names, importance)),
        key=lambda row: row["importance"],
        reverse=True,
    )

    metadata = {
        "model_type": "RandomForestClassifier (scikit-learn)",
        "n_estimators": int(model.n_estimators),
        "best_parameters": {key: (None if value is None else value) for key, value in search.best_params_.items()},
        "class_weight": "balanced_subsample",
        "random_state": int(config.RF_RANDOM_STATE),
        "feature_names": feature_names,
        "n_features": len(feature_names),
        "training_events": int(X_train.shape[0]),
        "training_catalogues": int(len(np.unique(train["catalogue_id"]))),
        "label_definition": "0 = background event, 1 = triggered event (from the ETAS simulation)",
        "note": (
            "The paper used 30 bagged trees with MATLAB's fitcensemble; this implementation "
            "uses a scikit-learn RandomForest with the same bagging principle and a small "
            "cross-validated search over tree complexity."
        ),
    }

    metrics = {
        "n_estimators": int(model.n_estimators),
        "training": train_metrics,
        "testing": test_metrics,
        "per_catalogue": per_catalogue,
        "feature_importance": importance_rows,
        "hyperparameter_search": {
            "grid": config.RF_SEARCH_GRID,
            "cv_folds": int(config.RF_CV_FOLDS),
            "search_rows": int(len(y_search)),
            "scoring": "f1",
            "results": cv_rows,
            "best_params": metadata["best_parameters"],
            "search_time_seconds": float(search_time),
        },
        "training_time_seconds": float(training_time),
        "labels": {"0": "background", "1": "triggered"},
    }

    joblib.dump(model, MODEL_PATH)
    save_json(FEATURE_NAMES_PATH, feature_names)
    save_json(METADATA_PATH, metadata)
    save_json(METRICS_PATH, metrics)

    print()
    print("Evaluation on the held-out synthetic test catalogues:")
    print_table(
        ["metric", "value"],
        [
            ("accuracy", f"{test_metrics['accuracy']:.4f}"),
            ("precision (triggered)", f"{test_metrics['precision']:.4f}"),
            ("recall (triggered)", f"{test_metrics['recall']:.4f}"),
            ("F1 (triggered)", f"{test_metrics['f1']:.4f}"),
            ("background accuracy", f"{test_metrics['background_accuracy']:.4f}"),
            ("triggered accuracy", f"{test_metrics['triggered_accuracy']:.4f}"),
        ],
    )
    print()
    print(
        f"Per-catalogue accuracy: {per_catalogue['mean_accuracy']:.4f} "
        f"+/- {per_catalogue['std_accuracy']:.4f} "
        f"({per_catalogue['n_catalogues']} test catalogues)"
    )
    print("\nConfusion matrix (rows = true, columns = predicted):")
    matrix = test_metrics["confusion_matrix"]
    print_table(
        ["", "pred background", "pred triggered"],
        [
            ("true background", matrix[0][0], matrix[0][1]),
            ("true triggered", matrix[1][0], matrix[1][1]),
        ],
    )
    print("\nTen most important features:")
    print_table(
        ["feature", "importance"],
        [(row["feature"], row["importance"]) for row in importance_rows[:10]],
    )
    print()
    print(f"Model saved to   : {MODEL_PATH}")
    print(f"Metrics saved to : {METRICS_PATH}")
    return metrics


def load_trained_model() -> tuple[RandomForestClassifier, list[str]]:
    """Load the trained forest and its feature names."""
    if not MODEL_PATH.exists():
        raise MissingPrerequisite(
            "No trained model was found.\n"
            "Run menu option 7 (Train Random Forest classifier) first."
        )
    model = joblib.load(MODEL_PATH)
    names = load_json(FEATURE_NAMES_PATH)
    return model, [str(name) for name in names]


if __name__ == "__main__":  # pragma: no cover
    run_training()
