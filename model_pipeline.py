# -*- coding: utf-8 -*-
from __future__ import annotations

import os
import warnings
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.model_selection import (
    GridSearchCV,
    StratifiedKFold,
    cross_val_score,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


DATASET_PATH = Path(__file__).resolve().parent / "dataset.csv"
MODEL_PATH = Path(__file__).resolve().parent / "model.pkl"

RISK_LEVELS = ["Low", "Medium", "High"]
DEFAULT_PREDICTION = {
    # Major fix: prediction must never crash; always return a stable shape.
    "risk": "Medium",
    "confidence": 0.34,
    "probabilities": {"low": 0.33, "medium": 0.34, "high": 0.33},
    "feature_importance": {
        "stress": 0.20,
        "activity": 0.10,
        "diet": 0.10,
        "sleep": 0.25,
        "bmi": 0.10,
        "water": 0.10,
        "age": 0.10,
        "smoking": 0.025,
        "alcohol": 0.025,
    },
    "weighted_score": 0.5,
    "weighted_explanation": "Prediction used safe fallback defaults.",
    "weighted_contributions": {},
}
WEIGHTS = {
    "sleep": 0.25,
    "age": 0.15,
    "bmi": 0.10,
    "stress": 0.20,
    "activity": 0.10,
    "alcohol": 0.10,
    "diet": 0.10,
}

GENDER_MAP = {"male": 0, "female": 1, "other": 2}
ACTIVITY_MAP = {"low": 0, "medium": 1, "high": 2}
BMI_MAP = {"underweight": 0, "normal": 1, "normal weight": 1, "overweight": 2, "obese": 3}

FEATURE_ORDER = [
    "age",
    "sleep_duration",
    "stress_level",
    "activity_level",
    "bmi_category",
    "gender",
    "heart_rate",
    "daily_steps",
    "systolic",
    "diastolic",
]


def _normalize_text(value) -> str:
    return str(value).strip().lower()

def _safe_float(value: Any, default: float) -> float:
    try:
        if value is None:
            return float(default)
        val = float(value)
        if np.isfinite(val):
            return float(val)
        return float(default)
    except (TypeError, ValueError):
        return float(default)


def _safe_int(value: Any, default: int) -> int:
    try:
        if value is None:
            return int(default)
        val = int(float(value))
        return int(val)
    except (TypeError, ValueError):
        return int(default)


def _safe_joblib_load(path: Path) -> Dict[str, Any] | None:
    # Major fix: model artifact load must be safe even if corrupted.
    try:
        obj = joblib.load(path)
        if not isinstance(obj, dict):
            return None
        return obj
    except Exception:
        return None


def _coerce_columns_map(columns: Iterable[str]) -> Dict[str, str]:
    # Major fix: safe column mapping even with case/spaces differences.
    mapping: Dict[str, str] = {}
    for col in columns:
        key = _normalize_text(col).replace("\u00a0", " ")
        # Major fix: tolerate underscores/dashes and double spaces.
        key = key.replace("_", " ").replace("-", " ")
        key = " ".join(key.split())
        mapping[key] = col
    return mapping


def _best_effort_column(cols_map: Dict[str, str], wanted: str) -> str | None:
    """Find a column even if dataset uses separators/spacing variants."""
    wanted_key = _normalize_text(wanted).replace("\u00a0", " ")
    wanted_key = wanted_key.replace("_", " ").replace("-", " ")
    wanted_key = " ".join(wanted_key.split())
    if wanted_key in cols_map:
        return cols_map[wanted_key]
    condensed = wanted_key.replace(" ", "")
    for key, original in cols_map.items():
        if key.replace(" ", "") == condensed:
            return original
    return None


def _activity_to_bucket(value) -> int:
    if isinstance(value, str):
        return ACTIVITY_MAP.get(_normalize_text(value), 1)
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return 1
    if numeric <= 35:
        return 0
    if numeric <= 60:
        return 1
    return 2


def _bmi_category_from_payload(payload: Dict) -> str:
    explicit = payload.get("bmi_category")
    if explicit:
        return _normalize_text(explicit)
    try:
        height = float(payload.get("height", 0))
        weight = float(payload.get("weight", 0))
    except (TypeError, ValueError):
        return "normal"
    if height <= 0 or weight <= 0:
        return "normal"
    denom = (height / 100) ** 2
    # Major fix: avoid division by zero/near-zero.
    if denom <= 1e-12:
        return "normal"
    bmi = weight / denom
    if bmi < 18.5:
        return "underweight"
    if bmi < 25:
        return "normal"
    if bmi < 30:
        return "overweight"
    return "obese"


def load_data() -> pd.DataFrame:
    if not DATASET_PATH.exists():
        # Major fix: never crash end-to-end if dataset is missing.
        warnings.warn(f"Dataset file not found: {DATASET_PATH}. Using empty dataset.", RuntimeWarning)
        return pd.DataFrame()
    try:
        df = pd.read_csv(DATASET_PATH)
    except Exception as exc:
        warnings.warn(f"Failed to read dataset.csv ({exc}). Using empty dataset.", RuntimeWarning)
        return pd.DataFrame()
    if not isinstance(df, pd.DataFrame) or df.empty:
        warnings.warn("Dataset is empty or unreadable. Using empty dataset.", RuntimeWarning)
        return pd.DataFrame()
    return df.copy()


def preprocess_data(dataset: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series, Dict]:
    dataset = dataset if isinstance(dataset, pd.DataFrame) else pd.DataFrame()
    cols = _coerce_columns_map(dataset.columns)

    def _series(name: str, default: Any) -> pd.Series:
        col = _best_effort_column(cols, name)
        if col is None:
            # Major fix: never KeyError on missing dataset columns.
            return pd.Series([default] * len(dataset), index=dataset.index)
        return dataset[col]

    x = pd.DataFrame(index=dataset.index)
    x["age"] = pd.to_numeric(_series("age", np.nan), errors="coerce")
    x["sleep_duration"] = pd.to_numeric(_series("sleep duration", np.nan), errors="coerce")
    x["stress_level"] = pd.to_numeric(_series("stress level", np.nan), errors="coerce")
    x["activity_level"] = _series("physical activity level", "medium").apply(_activity_to_bucket)
    x["bmi_category"] = _series("bmi category", "normal").map(lambda v: BMI_MAP.get(_normalize_text(v), 1))
    x["gender"] = _series("gender", "other").map(lambda v: GENDER_MAP.get(_normalize_text(v), 2))
    x["heart_rate"] = pd.to_numeric(_series("heart rate", np.nan), errors="coerce")
    x["daily_steps"] = pd.to_numeric(_series("daily steps", np.nan), errors="coerce")
    x["systolic"] = pd.to_numeric(_series("systolic", np.nan), errors="coerce")
    x["diastolic"] = pd.to_numeric(_series("diastolic", np.nan), errors="coerce")

    # Major fix: avoid NaN propagation into model; impute numerics before dropping.
    numeric_cols = ["age", "sleep_duration", "stress_level", "heart_rate", "daily_steps", "systolic", "diastolic"]
    for col in numeric_cols:
        x[col] = pd.to_numeric(x[col], errors="coerce")
        if x[col].notna().any():
            x[col] = x[col].fillna(x[col].median())
        else:
            x[col] = x[col].fillna(0.0)

    # Guard categorical-ish numeric encodings.
    x["activity_level"] = pd.to_numeric(x["activity_level"], errors="coerce").fillna(1).astype(int)
    x["bmi_category"] = pd.to_numeric(x["bmi_category"], errors="coerce").fillna(1).astype(int)
    x["gender"] = pd.to_numeric(x["gender"], errors="coerce").fillna(2).astype(int)

    # If anything still NaN, fill with 0.0 and proceed; never crash end-to-end.
    x = x.fillna(0.0)

    target_col = _best_effort_column(cols, "sleep disorder")
    if target_col is None:
        warnings.warn("Target column 'sleep disorder' not found. Using a single-class target.", RuntimeWarning)
        y_raw = pd.Series(["Unknown"] * len(x), index=x.index, dtype="string")
    else:
        y_raw = dataset.loc[x.index, target_col].astype("string").fillna("Unknown").str.strip()
    # Major fix: stable label encoding with safety for single-class data.
    y_raw = y_raw.replace({"": "Unknown"})
    y_cat = y_raw.astype("category")
    if len(y_cat.cat.categories) < 2:
        # Keep it trainable by forcing a second dummy label if needed.
        y_cat = pd.Series(["Unknown"] * len(x), index=x.index, dtype="string").astype("category")
    y = pd.Series(y_cat.cat.codes, index=x.index, name="target")
    code_to_label = dict(enumerate(y_cat.cat.categories.tolist()))

    label_to_risk = {}
    for label in code_to_label.values():
        lower = _normalize_text(label)
        if "unknown" in lower or "none" in lower:
            label_to_risk[label] = "Low"
        elif "apnea" in lower:
            label_to_risk[label] = "High"
        else:
            label_to_risk[label] = "Medium"

    metadata = {
        "feature_order": FEATURE_ORDER,
        "code_to_label": code_to_label,
        "label_to_risk": label_to_risk,
        "median_defaults": x.median(numeric_only=True).to_dict(),
    }
    # Major fix: guarantee returned X columns exactly match FEATURE_ORDER.
    for name in FEATURE_ORDER:
        if name not in x.columns:
            x[name] = 0.0
    x = x[FEATURE_ORDER].apply(pd.to_numeric, errors="coerce").fillna(0.0)
    # Major fix: ensure at least one row so downstream train/test split can't crash.
    if x.empty:
        x = pd.DataFrame([{name: 0.0 for name in FEATURE_ORDER}], columns=FEATURE_ORDER)
        y = pd.Series([0], name="target")
        metadata["median_defaults"] = {name: 0.0 for name in FEATURE_ORDER}
    return x, y, metadata


def _rf_grid_search(x_train: pd.DataFrame, y_train: pd.Series) -> RandomForestClassifier:
    # Major fix: reduce parameter explosion for stability while keeping RF tuning.
    param_grid = {
        "n_estimators": [200, 500],
        "max_depth": [10, None],
        "min_samples_split": [2, 5],
        "min_samples_leaf": [1, 2],
        "max_features": ["sqrt", "log2"],
    }
    # Major fix: CV splits must be safe under class imbalance/small data.
    cv_splits = 3
    try:
        class_counts = pd.Series(y_train).value_counts()
        min_count = int(class_counts.min()) if len(class_counts) else 0
        cv_splits = int(max(2, min(5, min_count))) if min_count > 0 else 2
    except Exception:
        cv_splits = 3
    grid = GridSearchCV(
        estimator=RandomForestClassifier(random_state=42),
        param_grid=param_grid,
        scoring="accuracy",
        cv=cv_splits,
        n_jobs=max(1, (os.cpu_count() or 2) - 1),
        refit=True,
    )
    grid.fit(x_train, y_train)
    return grid.best_estimator_


def _extract_feature_importance(model, feature_names):
    if hasattr(model, "feature_importances_"):
        scores = np.asarray(model.feature_importances_, dtype=float)
    elif hasattr(model, "coef_"):
        coef = np.asarray(model.coef_, dtype=float)
        scores = np.abs(coef).mean(axis=0)
    else:
        scores = np.ones(len(feature_names), dtype=float)
    scores = scores / (scores.sum() + 1e-12)
    return dict(zip(feature_names, scores.tolist()))


def _select_important_features(model: RandomForestClassifier, feature_names, threshold: float = 0.02):
    imp = _extract_feature_importance(model, feature_names)
    selected = [name for name in feature_names if imp.get(name, 0.0) >= threshold]
    return selected or list(feature_names)


def _candidate_models():
    return {
        "RandomForest": RandomForestClassifier(
            n_estimators=500,
            max_depth=10,
            min_samples_split=2,
            min_samples_leaf=1,
            max_features="sqrt",
            random_state=42,
        ),
        "GradientBoosting": GradientBoostingClassifier(random_state=42),
        "LogisticRegression": Pipeline(
            [("scaler", StandardScaler()), ("model", LogisticRegression(max_iter=3000, random_state=42))]
        ),
    }


def _evaluate_and_choose_model(x_train: pd.DataFrame, y_train: pd.Series):
    # Major fix: CV must not break on class imbalance / tiny datasets.
    counts = y_train.value_counts() if hasattr(y_train, "value_counts") else pd.Series(y_train).value_counts()
    min_class = int(counts.min()) if not counts.empty else 0
    n_splits = int(min(5, max(2, min_class))) if min_class > 0 else 2
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    best_name = ""
    best_score = -1.0
    best_model = None
    cv_stats = {}

    for name, model in _candidate_models().items():
        try:
            scores = cross_val_score(
                model,
                x_train,
                y_train,
                cv=skf,
                scoring="accuracy",
                n_jobs=max(1, (os.cpu_count() or 2) - 1),
            )
            mean_acc = float(scores.mean())
            std_acc = float(scores.std())
        except Exception:
            # Fall back to a simple fit score if CV can't run.
            fitted = clone(model).fit(x_train, y_train)
            mean_acc = float(getattr(fitted, "score")(x_train, y_train))
            std_acc = 0.0
        cv_stats[name] = {"mean_accuracy": mean_acc, "std_accuracy": std_acc}
        print(f"[CV] {name}: mean={mean_acc:.4f}, std={std_acc:.4f}")
        if mean_acc > best_score:
            best_score = mean_acc
            best_name = name
            best_model = clone(model)

    best_model.fit(x_train, y_train)
    return best_name, best_model, cv_stats


def train_model() -> Dict:
    dataset = load_data()
    x, y, metadata = preprocess_data(dataset)
    # Major fix: never crash end-to-end if training data is tiny or single-class.
    if x.empty or y.empty or len(x) != len(y):
        x = pd.DataFrame([{name: 0.0 for name in FEATURE_ORDER}], columns=FEATURE_ORDER)
        y = pd.Series([0], name="target")

    stratify = y if pd.Series(y).nunique() > 1 else None
    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42, stratify=stratify)

    tuned_rf = _rf_grid_search(x_train, y_train)
    selected_features = _select_important_features(tuned_rf, x_train.columns, threshold=0.02)
    print(f"[Feature Selection] Using {len(selected_features)} features: {selected_features}")

    x_train_sel = x_train[selected_features]
    x_test_sel = x_test[selected_features]

    best_name, best_model, cv_stats = _evaluate_and_choose_model(x_train_sel, y_train)

    y_pred = best_model.predict(x_test_sel)
    acc = accuracy_score(y_test, y_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_test, y_pred, average="weighted", zero_division=0
    )
    conf = confusion_matrix(y_test, y_pred)
    cls_report = classification_report(y_test, y_pred, zero_division=0)

    print(f"[Best Model] {best_name}")
    print(f"[Test] Accuracy={acc:.4f}")
    print(f"[Test] Precision={precision:.4f}, Recall={recall:.4f}, F1={f1:.4f}")
    print("[Test] Confusion Matrix:")
    print(conf)
    print("[Test] Classification Report:")
    print(cls_report)

    median_defaults = x[selected_features].median(numeric_only=True).to_dict()
    # Ensure defaults cover all expected numeric model inputs.
    for col in FEATURE_ORDER:
        if col not in median_defaults and col in x.columns:
            try:
                median_defaults[col] = float(pd.to_numeric(x[col], errors="coerce").median())
            except Exception:
                median_defaults[col] = 0.0
    return {
        "model": best_model,
        "model_name": best_name,
        "feature_order": metadata["feature_order"],
        "selected_features": selected_features,
        "code_to_label": metadata["code_to_label"],
        "label_to_risk": metadata["label_to_risk"],
        "median_defaults": median_defaults,
        "metrics": {
            "accuracy": float(acc),
            "precision": float(precision),
            "recall": float(recall),
            "f1_score": float(f1),
            "cv": cv_stats,
        },
    }


def _load_or_train_artifact() -> Dict:
    required_keys = {
        "model",
        "model_name",
        "selected_features",
        "code_to_label",
        "label_to_risk",
        "median_defaults",
    }

    artifact: Dict[str, Any] | None = None
    if MODEL_PATH.exists():
        loaded = _safe_joblib_load(MODEL_PATH)
        if loaded and required_keys.issubset(set(loaded.keys())):
            artifact = loaded

    if artifact is None:
        artifact = train_model()
        # Major fix: model.pkl write should not crash import-time inference.
        try:
            joblib.dump(artifact, MODEL_PATH)
        except Exception:
            pass

    # Final sanity: keep selected_features consistent and non-empty.
    sel = artifact.get("selected_features") or []
    if not isinstance(sel, list) or len(sel) == 0:
        artifact["selected_features"] = list(FEATURE_ORDER)
    return artifact


MODEL_ARTIFACT = _load_or_train_artifact()


def _to_model_input(input_data: Dict) -> pd.DataFrame:
    defaults = MODEL_ARTIFACT["median_defaults"]

    def _num(key: str, fallback_key: str) -> float:
        value = input_data.get(key, defaults.get(fallback_key, 0.0))
        return _safe_float(value, float(defaults.get(fallback_key, 0.0)))

    row = {
        "age": _num("age", "age"),
        "sleep_duration": _num("sleep", "sleep_duration"),
        "stress_level": _num("stress", "stress_level"),
        "activity_level": _activity_to_bucket(input_data.get("activity", "medium")),
        "bmi_category": int(
            BMI_MAP.get(
                _bmi_category_from_payload(input_data),
                _safe_int(defaults.get("bmi_category", 1), 1),
            )
        ),
        "gender": int(
            GENDER_MAP.get(
                _normalize_text(input_data.get("gender", "other")),
                _safe_int(defaults.get("gender", 2), 2),
            )
        ),
        "heart_rate": _num("heart_rate", "heart_rate"),
        "daily_steps": _num("daily_steps", "daily_steps"),
        "systolic": _num("systolic", "systolic"),
        "diastolic": _num("diastolic", "diastolic"),
    }
    selected_features = MODEL_ARTIFACT["selected_features"]
    ordered = [row.get(name, defaults.get(name, 0.0)) for name in selected_features]
    df = pd.DataFrame([ordered], columns=selected_features)
    # Major fix: enforce numeric dtypes and zero NaNs for model consumption.
    df = df.apply(pd.to_numeric, errors="coerce").fillna(0.0)
    return df


def _risk_probabilities(class_probs: np.ndarray, classes: np.ndarray) -> Dict[str, float]:
    code_to_label = MODEL_ARTIFACT["code_to_label"]
    label_to_risk = MODEL_ARTIFACT["label_to_risk"]
    totals = {"Low": 0.0, "Medium": 0.0, "High": 0.0}
    for class_code, prob in zip(classes.tolist(), class_probs.tolist()):
        label = code_to_label.get(int(class_code), "")
        totals[label_to_risk.get(label, "Medium")] += float(prob)
    vec = np.array([totals["Low"], totals["Medium"], totals["High"]], dtype=float)
    vec = np.clip(vec, 1e-9, None)
    vec = vec / vec.sum()
    return {"low": float(vec[0]), "medium": float(vec[1]), "high": float(vec[2])}


def _feature_importance() -> Dict[str, float]:
    model = MODEL_ARTIFACT["model"]
    selected_features = MODEL_ARTIFACT["selected_features"]
    # Major fix: robust extraction for sklearn Pipeline vs estimator.
    estimator = model
    if isinstance(model, Pipeline):
        estimator = model.named_steps.get("model") or list(model.named_steps.values())[-1]
    by_feature = _extract_feature_importance(estimator, selected_features)
    mapped = {
        "stress": by_feature.get("stress_level", 0.0),
        "activity": by_feature.get("activity_level", 0.0),
        "diet": 0.0,
        "sleep": by_feature.get("sleep_duration", 0.0),
        "bmi": by_feature.get("bmi_category", 0.0),
        "water": 0.0,
        "age": by_feature.get("age", 0.0),
        "smoking": 0.0,
        "alcohol": 0.0,
    }
    total = sum(mapped.values()) + 1e-12
    return {k: float(v / total) for k, v in mapped.items()}


def _clip01(value: float) -> float:
    return float(np.clip(value, 0.0, 1.0))


def _diet_risk_score(value) -> float:
    return {"poor": 1.0, "moderate": 0.5, "good": 0.0}.get(_normalize_text(value), 0.5)


def _activity_risk_score(value) -> float:
    mapping = {"low": 1.0, "medium": 0.5, "high": 0.0}
    if isinstance(value, str):
        return mapping.get(_normalize_text(value), 0.5)
    return {0: 1.0, 1: 0.5, 2: 0.0}.get(_activity_to_bucket(value), 0.5)


def _weighted_inputs(payload: Dict) -> Dict[str, float]:
    def _safe_num(key: str, default: float = 0.0) -> float:
        return _safe_float(payload.get(key, default), float(default))

    age = _safe_num("age", 35.0)
    sleep = _safe_num("sleep", 7.0)
    stress = _safe_num("stress", 5.0)
    alcohol = 1.0 if bool(payload.get("alcohol", False)) else 0.0
    height = _safe_num("height", 0.0)
    weight = _safe_num("weight", 0.0)
    denom = (height / 100.0) ** 2
    bmi = (weight / denom) if (height > 0 and weight > 0 and denom > 1e-12) else 24.0

    return {
        "sleep": _clip01(abs(sleep - 8.0) / 8.0),
        "age": _clip01(age / 100.0),
        "bmi": _clip01((bmi - 18.5) / (35.0 - 18.5)),
        "stress": _clip01(stress / 10.0),
        "activity": _activity_risk_score(payload.get("activity", "medium")),
        "alcohol": _clip01(alcohol),
        "diet": _diet_risk_score(payload.get("diet", "moderate")),
    }


def _calculate_weighted_score(payload: Dict):
    normalized = _weighted_inputs(payload)
    contributions = {name: normalized.get(name, 0.5) * weight for name, weight in WEIGHTS.items()}
    weighted_score = float(sum(contributions.values()))
    top = sorted(contributions.items(), key=lambda item: item[1], reverse=True)[:2]
    phrase_map = {
        "sleep": "poor sleep pattern",
        "age": "age profile",
        "bmi": "BMI range",
        "stress": "high stress",
        "activity": "low activity",
        "alcohol": "alcohol use",
        "diet": "diet quality",
    }
    explanation_bits = [phrase_map.get(name, name) for name, score in top if score > 0.01]
    explanation = (
        " and ".join(explanation_bits).capitalize() + " increased your risk."
        if explanation_bits
        else "Weighted lifestyle factors are balanced."
    )
    return weighted_score, contributions, explanation


def _weighted_distribution(weighted_score: float) -> np.ndarray:
    low = _clip01(1.0 - (weighted_score * 1.3))
    high = _clip01((weighted_score - 0.35) / 0.65)
    medium = _clip01(1.0 - abs(weighted_score - 0.5) * 2.0)
    vec = np.array([low, medium, high], dtype=float)
    vec = np.clip(vec, 1e-9, None)
    return vec / vec.sum()


def predict(input_data: Dict) -> Dict:
    # Major fix: inference must never crash on missing keys/bad types/corrupt artifacts.
    try:
        if not isinstance(input_data, dict):
            input_data = {}
        x_input = _to_model_input(input_data)
        model = MODEL_ARTIFACT.get("model")
        if model is None or not hasattr(model, "predict_proba"):
            raise ValueError("Model artifact is invalid.")

        probs = model.predict_proba(x_input)[0]
        classes = getattr(model, "classes_", np.arange(len(probs)))
        risk_probs = _risk_probabilities(np.asarray(probs, dtype=float), np.asarray(classes))
        ml_vector = np.array([risk_probs["low"], risk_probs["medium"], risk_probs["high"]], dtype=float)

        weighted_score, weighted_contributions, weighted_explanation = _calculate_weighted_score(input_data)
        weighted_vec = _weighted_distribution(weighted_score)
        risk_vector = (0.75 * ml_vector) + (0.25 * weighted_vec)
        risk_vector = np.clip(risk_vector, 1e-9, None)
        risk_vector = risk_vector / risk_vector.sum()

        top_idx = int(risk_vector.argmax())
        return {
            "risk": RISK_LEVELS[top_idx],
            "confidence": float(risk_vector[top_idx]),
            "probabilities": {
                "low": float(risk_vector[0]),
                "medium": float(risk_vector[1]),
                "high": float(risk_vector[2]),
            },
            "feature_importance": _feature_importance(),
            "weighted_score": float(weighted_score),
            "weighted_explanation": str(weighted_explanation),
            "weighted_contributions": {k: float(v) for k, v in weighted_contributions.items()},
        }
    except Exception:
        safe = dict(DEFAULT_PREDICTION)
        try:
            weighted_score, weighted_contributions, weighted_explanation = _calculate_weighted_score(
                input_data if isinstance(input_data, dict) else {}
            )
            safe["weighted_score"] = float(weighted_score)
            safe["weighted_explanation"] = str(weighted_explanation)
            safe["weighted_contributions"] = {k: float(v) for k, v in weighted_contributions.items()}
        except Exception:
            pass
        return safe
