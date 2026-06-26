#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import pickle
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import accuracy_score, log_loss, roc_auc_score
from sklearn.model_selection import TimeSeriesSplit

try:
    from xgboost import XGBClassifier
except ImportError:  # pragma: no cover
    XGBClassifier = None

from build_prop_dataset import build_prop_datasets
from features import (
    HITS_PROP_FEATURE_COLUMNS,
    HR_PROP_FEATURE_COLUMNS,
    K_PROP_FEATURE_COLUMNS,
    NRFI_PROP_FEATURE_COLUMNS,
    RBI_PROP_FEATURE_COLUMNS,
)
from paths import MODEL_DATASET_DIR


BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = MODEL_DATASET_DIR

PROP_MODEL_CONFIG = {
    "hr": {
        "feature_names": HR_PROP_FEATURE_COLUMNS,
        "artifact_path": BASE_DIR / "hr_prop_model.pkl",
        "min_rows": 20,
    },
    "hits": {
        "feature_names": HITS_PROP_FEATURE_COLUMNS,
        "artifact_path": BASE_DIR / "hits_prop_model.pkl",
        "min_rows": 20,
    },
    "rbi": {
        "feature_names": RBI_PROP_FEATURE_COLUMNS,
        "artifact_path": BASE_DIR / "rbi_prop_model.pkl",
        "min_rows": 20,
    },
    "k": {
        "feature_names": K_PROP_FEATURE_COLUMNS,
        "artifact_path": BASE_DIR / "k_prop_model.pkl",
        "min_rows": 20,
    },
    "nrfi": {
        "feature_names": NRFI_PROP_FEATURE_COLUMNS,
        "artifact_path": BASE_DIR / "nrfi_prop_model.pkl",
        "min_rows": 20,
    },
}


def utc_now_iso() -> str:
    return datetime.now(UTC).isoformat()


def split_by_date(df: pd.DataFrame, date_column: str, target_column: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    ordered = df.sort_values([date_column]).reset_index(drop=True)
    unique_dates = ordered[date_column].dropna().unique().tolist()
    if len(unique_dates) < 6:
        cut = max(1, int(len(ordered) * 0.8))
        return ordered.iloc[:cut].copy(), ordered.iloc[cut:].copy()
    holdout = set(unique_dates[max(1, int(len(unique_dates) * 0.8)):])
    train_df = ordered[~ordered[date_column].isin(holdout)].copy()
    valid_df = ordered[ordered[date_column].isin(holdout)].copy()
    if train_df[target_column].nunique() < 2 or valid_df[target_column].nunique() < 2:
        cut = max(1, int(len(ordered) * 0.8))
        return ordered.iloc[:cut].copy(), ordered.iloc[cut:].copy()
    return train_df, valid_df


def evaluate_probabilities(y_true: pd.Series, probs: list[float]) -> dict[str, float | None]:
    if len(y_true) == 0:
        return {"accuracy": None, "auc": None, "log_loss": None}
    clipped = [min(0.999, max(0.001, float(prob))) for prob in probs]
    preds = [1 if prob >= 0.5 else 0 for prob in clipped]
    metrics: dict[str, float | None] = {
        "accuracy": float(accuracy_score(y_true, preds)),
        "auc": None,
        "log_loss": None,
    }
    try:
        if y_true.nunique() > 1:
            metrics["auc"] = float(roc_auc_score(y_true, clipped))
    except Exception:
        metrics["auc"] = None
    try:
        metrics["log_loss"] = float(log_loss(y_true, clipped, labels=[0, 1]))
    except Exception:
        metrics["log_loss"] = None
    return metrics


def calibration_curve_points(y_true: pd.Series, probs: list[float], bins: int = 5) -> list[dict[str, float]]:
    if len(y_true) == 0:
        return []
    frame = pd.DataFrame({"y": y_true.astype(float), "prob": probs})
    frame["bucket"] = pd.cut(frame["prob"], bins=bins, labels=False, include_lowest=True)
    curve = []
    for bucket, sample in frame.groupby("bucket"):
        if sample.empty:
            continue
        curve.append(
            {
                "bucket": int(bucket),
                "predicted": round(float(sample["prob"].mean()), 4),
                "actual": round(float(sample["y"].mean()), 4),
                "sample_size": int(len(sample)),
            }
        )
    return curve


def summarize_feature_importance(model: Any, feature_names: list[str], limit: int = 8) -> list[dict[str, Any]]:
    values = getattr(model, "feature_importances_", None)
    if values is None:
        return []
    pairs = sorted(zip(feature_names, values), key=lambda item: item[1], reverse=True)
    return [{"feature": name, "importance": round(float(score), 6)} for name, score in pairs[:limit]]


def best_xgb_model(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_valid: pd.DataFrame,
    y_valid: pd.Series,
) -> tuple[Any, dict[str, Any]]:
    if XGBClassifier is None:
        raise RuntimeError("xgboost is not installed")
    candidates = [
        {"max_depth": 3, "learning_rate": 0.05, "n_estimators": 180, "subsample": 0.9, "colsample_bytree": 0.9},
        {"max_depth": 4, "learning_rate": 0.05, "n_estimators": 240, "subsample": 0.9, "colsample_bytree": 0.85},
        {"max_depth": 5, "learning_rate": 0.03, "n_estimators": 300, "subsample": 0.85, "colsample_bytree": 0.85},
    ]
    best_model = None
    best_params = None
    best_score = -1.0
    for params in candidates:
        cv_score = -1.0
        splits = min(5, max(2, len(X_train) // 40)) if len(X_train) >= 80 else 0
        if splits >= 2 and y_train.nunique() > 1:
            fold_scores = []
            tscv = TimeSeriesSplit(n_splits=splits)
            for train_idx, test_idx in tscv.split(X_train):
                x_fold_train = X_train.iloc[train_idx]
                y_fold_train = y_train.iloc[train_idx]
                x_fold_test = X_train.iloc[test_idx]
                y_fold_test = y_train.iloc[test_idx]
                if y_fold_train.nunique() < 2 or y_fold_test.nunique() < 2:
                    continue
                fold_model = XGBClassifier(
                    objective="binary:logistic",
                    eval_metric="logloss",
                    random_state=42,
                    n_jobs=1,
                    **params,
                )
                fold_model.fit(x_fold_train, y_fold_train)
                fold_probs = fold_model.predict_proba(x_fold_test)[:, 1]
                try:
                    fold_scores.append(float(roc_auc_score(y_fold_test, fold_probs)))
                except Exception:
                    continue
            if fold_scores:
                cv_score = sum(fold_scores) / len(fold_scores)
        model = XGBClassifier(
            objective="binary:logistic",
            eval_metric="logloss",
            random_state=42,
            n_jobs=1,
            **params,
        )
        model.fit(X_train, y_train)
        probs = model.predict_proba(X_valid)[:, 1]
        metrics = evaluate_probabilities(y_valid, list(probs))
        score = cv_score if cv_score >= 0 else (metrics.get("auc") if metrics.get("auc") is not None else -1.0)
        if score > best_score:
            best_model = model
            best_params = params
            best_score = score
    if best_model is None or best_params is None:
        raise RuntimeError("unable to select XGBoost parameters")
    return best_model, best_params


def prepare_frame(df: pd.DataFrame, feature_names: list[str]) -> pd.DataFrame:
    frame = df.copy()
    for feature_name in feature_names:
        if feature_name not in frame.columns:
            frame[feature_name] = 0.0
    frame[feature_names] = frame[feature_names].apply(pd.to_numeric, errors="coerce").fillna(0.0)
    frame["target"] = pd.to_numeric(frame["target"], errors="coerce")
    frame = frame.dropna(subset=["target"]).copy()
    frame["target"] = frame["target"].astype(int)
    return frame


def train_prop_model_candidate(prop_name: str, df: pd.DataFrame, *, test_mode: bool = False, force: bool = False) -> dict[str, Any]:
    config = PROP_MODEL_CONFIG[prop_name]
    feature_names = list(config["feature_names"])
    frame = prepare_frame(df, feature_names)
    min_rows = 10 if test_mode else int(config["min_rows"])
    if len(frame) < min_rows and not force:
        return {"model": prop_name, "status": "skipped", "reason": f"needs {min_rows} rows", "rows": len(frame)}
    if frame.empty or frame["target"].nunique() < 2:
        return {"model": prop_name, "status": "skipped", "reason": "insufficient outcome diversity", "rows": len(frame)}

    train_df, valid_df = split_by_date(frame, "date", "target")
    if train_df.empty or valid_df.empty or train_df["target"].nunique() < 2:
        return {"model": prop_name, "status": "skipped", "reason": "insufficient class diversity", "rows": len(frame)}

    X_train = train_df[feature_names]
    y_train = train_df["target"].astype(int)
    X_valid = valid_df[feature_names]
    y_valid = valid_df["target"].astype(int)

    model, best_params = best_xgb_model(X_train, y_train, X_valid, y_valid)
    train_probs = model.predict_proba(X_train)[:, 1]
    valid_probs = model.predict_proba(X_valid)[:, 1]
    calibrator = None
    calibrated_valid_probs = valid_probs
    if y_train.nunique() > 1:
        try:
            calibrator = IsotonicRegression(out_of_bounds="clip")
            calibrator.fit(train_probs, y_train)
            calibrated_valid_probs = calibrator.predict(valid_probs)
        except Exception:
            calibrator = None
            calibrated_valid_probs = valid_probs

    metrics = evaluate_probabilities(y_valid, list(calibrated_valid_probs))
    artifact = {
        "model": model,
        "calibrator": calibrator,
        "feature_names": feature_names,
        "training_rows": len(frame),
        "validation_rows": len(valid_df),
        "metrics": metrics,
        "best_params": best_params,
        "feature_importance": summarize_feature_importance(model, feature_names),
        "calibration_curve": calibration_curve_points(y_valid, list(calibrated_valid_probs)),
        "created_at": utc_now_iso(),
        "prop_type": prop_name,
        "validation_X": X_valid.copy(),
        "validation_y": y_valid.copy(),
    }
    return {"model": prop_name, "status": "trained", "artifact": artifact, "rows": len(frame)}


def maybe_write_artifact(path: Path, artifact: dict[str, Any], *, dry_run: bool) -> None:
    if dry_run:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    artifact_to_store = {k: v for k, v in artifact.items() if k not in {"validation_X", "validation_y"}}
    with path.open("wb") as handle:
        pickle.dump(artifact_to_store, handle)


def train_prop_models(
    *,
    selected: str = "all",
    dry_run: bool = False,
    test_mode: bool = False,
    force: bool = False,
    out_dir: Path = BASE_DIR,
) -> dict[str, dict[str, Any]]:
    datasets = build_prop_datasets()
    selected_props = list(PROP_MODEL_CONFIG) if selected == "all" else [selected]
    results: dict[str, dict[str, Any]] = {}
    for prop_name in selected_props:
        candidate = train_prop_model_candidate(prop_name, datasets[prop_name], test_mode=test_mode, force=force)
        results[prop_name] = candidate
        if candidate.get("status") == "trained":
            artifact_path = out_dir / PROP_MODEL_CONFIG[prop_name]["artifact_path"].name
            maybe_write_artifact(artifact_path, candidate["artifact"], dry_run=dry_run)
    return results


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Diamond Savant prop ML models")
    parser.add_argument("--prop", choices=["all", "hr", "hits", "rbi", "k", "nrfi"], default="all")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--test", action="store_true")
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    results = train_prop_models(selected=args.prop, dry_run=args.dry_run, test_mode=args.test, force=args.force)
    print(json.dumps({
        key: {
            "status": value.get("status"),
            "rows": value.get("rows"),
            "reason": value.get("reason"),
            "metrics": (value.get("artifact") or {}).get("metrics"),
        }
        for key, value in results.items()
    }, indent=2))


if __name__ == "__main__":
    main()
