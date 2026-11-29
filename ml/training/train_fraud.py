import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.metrics import average_precision_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.ensemble import HistGradientBoostingClassifier, IsolationForest


# -----------------------------
# 1) Générateur de fraudes synthétiques
# -----------------------------
@dataclass
class FraudDataConfig:
    n_samples: int = 80000
    fraud_rate: float = 0.03
    seed: int = 42


MERCHANT_CATS = ["groceries", "electronics", "travel", "fuel", "fashion", "restaurants", "services"]
COUNTRIES = ["FR", "BE", "DE", "ES", "IT", "NL", "GB", "US"]


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def generate_synthetic_fraud_data(cfg: FraudDataConfig) -> pd.DataFrame:
    rng = np.random.default_rng(cfg.seed)

    # Features principales similaires au payload API
    amount = rng.lognormal(mean=4.2, sigma=0.9, size=cfg.n_samples)  # queue lourde
    amount = np.clip(amount, 1, 5000)

    merchant_category = rng.choice(MERCHANT_CATS, size=cfg.n_samples, p=[0.28, 0.16, 0.08, 0.12, 0.12, 0.16, 0.08])
    country = rng.choice(COUNTRIES, size=cfg.n_samples, p=[0.70, 0.05, 0.05, 0.04, 0.04, 0.04, 0.04, 0.04])
    hour = rng.integers(0, 24, size=cfg.n_samples)

    is_new_device = rng.binomial(1, p=0.10, size=cfg.n_samples).astype(bool)
    distance_from_home_km = rng.gamma(shape=2.0, scale=12.0, size=cfg.n_samples)  # mostly small distances
    distance_from_home_km = np.clip(distance_from_home_km, 0, 2000)

    # Modèle de probabilité de fraude (synthétique) :
    night = ((hour >= 23) | (hour <= 5)).astype(float)
    high_amount = (amount > 800).astype(float)
    far = (distance_from_home_km > 200).astype(float)
    risky_country = np.isin(country, ["US"]).astype(float)

    # électronique + nouvel appareil + nuit est un motif suspect classique
    is_electronics = (merchant_category == "electronics").astype(float)
    combo = is_electronics * is_new_device.astype(float) * night

    logit = (
        -4.0
        + 1.6 * night
        + 1.4 * high_amount
        + 1.2 * far
        + 1.0 * is_new_device.astype(float)
        + 0.9 * risky_country
        + 2.0 * combo
    )

    p = sigmoid(logit)

    # Calibrer grossièrement au taux de fraude désiré
    # Décaler les logits pour que la moyenne(p) ~ taux_fraude
    current_rate = float(p.mean())
    if current_rate > 0:
        shift = np.log(cfg.fraud_rate / (1 - cfg.fraud_rate)) - np.log(current_rate / (1 - current_rate))
        p = sigmoid(logit + shift)

    is_fraud = rng.binomial(1, p=np.clip(p, 0.0001, 0.9999))

    df = pd.DataFrame(
        {
            "amount": amount.round(2),
            "merchant_category": merchant_category,
            "country": country,
            "hour": hour,
            "is_new_device": is_new_device,
            "distance_from_home_km": distance_from_home_km.round(3),
            "is_fraud": is_fraud,
        }
    )
    return df


def true_fraud_logit(df: pd.DataFrame) -> np.ndarray:
    """
    Logit "réel" du générateur synthétique (à une constante près, sans effet sur l'AUC).
    Sert de plafond théorique : aucun modèle ne peut faire mieux, le reste est du bruit.
    """
    night = ((df["hour"] >= 23) | (df["hour"] <= 5)).astype(float)
    new_device = df["is_new_device"].astype(float)
    combo = (df["merchant_category"] == "electronics").astype(float) * new_device * night
    return np.asarray(
        1.6 * night
        + 1.4 * (df["amount"] > 800).astype(float)
        + 1.2 * (df["distance_from_home_km"] > 200).astype(float)
        + 1.0 * new_device
        + 0.9 * (df["country"] == "US").astype(float)
        + 2.0 * combo,
        dtype=float,
    )


# Seuils de décision utilisés par l'API (voir api/app/settings.py)
OPERATING_THRESHOLDS = [0.5, 0.7, 0.85]


def operating_points(y_true: np.ndarray, score: np.ndarray) -> dict:
    points = {}
    for th in OPERATING_THRESHOLDS:
        pred = (score >= th).astype(int)
        points[str(th)] = {
            "alert_rate": float(pred.mean()),
            "recall_fraud": float(recall_score(y_true, pred, zero_division=0)),
            "precision_fraud": float(precision_score(y_true, pred, zero_division=0)),
        }
    return points


# -----------------------------
# 2) Training
# -----------------------------
NUM_COLS = ["amount", "hour", "distance_from_home_km"]
CAT_COLS = ["merchant_category", "country"]
BOOL_COLS = ["is_new_device"]
TARGET = "is_fraud"


def build_preprocessor() -> ColumnTransformer:
    num = Pipeline([("scaler", StandardScaler())])
    cat = Pipeline([("onehot", OneHotEncoder(handle_unknown="ignore"))])

    return ColumnTransformer(
        transformers=[
            ("num", num, NUM_COLS),
            ("cat", cat, CAT_COLS),
            ("bool", "passthrough", BOOL_COLS),
        ],
        remainder="drop",
    )


def main():
    root = Path(__file__).resolve().parents[1]  # ml/
    out_dir = root / "artifacts" / "fraud"
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg = FraudDataConfig(
        n_samples=int(os.getenv("FR_N_SAMPLES", "80000")),
        fraud_rate=float(os.getenv("FR_FRAUD_RATE", "0.03")),
        seed=int(os.getenv("FR_SEED", "42")),
    )
    df = generate_synthetic_fraud_data(cfg)

    X = df.drop(columns=[TARGET])
    y = df[TARGET].to_numpy()
    fraud_rate = float(y.mean())

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=cfg.seed, stratify=y
    )

    # --- Baseline non supervisée : Isolation Forest ---
    # Entraînée sur des transactions "normales" uniquement (scénario sans labels).
    X_train_normal = X_train[y_train == 0]
    iso = Pipeline(steps=[
        ("preprocess", build_preprocessor()),
        ("model", IsolationForest(
            n_estimators=300,
            contamination=cfg.fraud_rate,
            random_state=cfg.seed,
            n_jobs=4,
        )),
    ])
    iso.fit(X_train_normal)
    iso_score = -iso.decision_function(X_test)  # plus haut = plus anormal
    iso_metrics = {
        "auc": float(roc_auc_score(y_test, iso_score)),
        "pr_auc": float(average_precision_score(y_test, iso_score)),
    }

    # --- Modèle déployé : Gradient Boosting supervisé ---
    # Les labels de fraude existent : un modèle supervisé les exploite directement.
    # Les arbres capturent seuls les interactions (nuit x nouvel appareil x électronique)
    # et les effets non linéaires de l'heure, sans feature engineering.
    # HistGradientBoosting (scikit-learn) : pas de dépendance supplémentaire côté API.
    model = Pipeline(steps=[
        ("preprocess", build_preprocessor()),
        ("model", HistGradientBoostingClassifier(
            max_iter=300,
            learning_rate=0.05,
            max_depth=4,
            class_weight="balanced",
            random_state=cfg.seed,
        )),
    ])
    model.fit(X_train, y_train)
    fraud_score = model.predict_proba(X_test)[:, 1]
    gb_metrics = {
        "auc": float(roc_auc_score(y_test, fraud_score)),
        "pr_auc": float(average_precision_score(y_test, fraud_score)),
        "operating_points": operating_points(y_test, fraud_score),
    }

    oracle = true_fraud_logit(X_test)
    oracle_metrics = {
        "auc": float(roc_auc_score(y_test, oracle)),
        "pr_auc": float(average_precision_score(y_test, oracle)),
    }

    model_path = out_dir / "model.joblib"
    joblib.dump(model, model_path)

    metrics = {
        "model": "hist_gradient_boosting",
        "auc": gb_metrics["auc"],
        "pr_auc": gb_metrics["pr_auc"],
        "operating_points": gb_metrics["operating_points"],
        "baseline_isolation_forest": iso_metrics,
        "oracle_metrics": oracle_metrics,
        "fraud_rate": fraud_rate,
        "data_config": asdict(cfg),
        "features_numeric": NUM_COLS,
        "features_categorical": CAT_COLS,
        "features_bool": BOOL_COLS,
        "target": TARGET,
        "score": "predict_proba (classe fraude, class_weight=balanced)",
    }
    with open(out_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)

    schema = {
        "input_features": {
            "numeric": NUM_COLS,
            "categorical": CAT_COLS,
            "bool": BOOL_COLS,
        },
        "merchant_category_allowed": MERCHANT_CATS,
        "country_allowed": COUNTRIES,
    }
    with open(out_dir / "schema.json", "w", encoding="utf-8") as f:
        json.dump(schema, f, indent=2, ensure_ascii=False)

    print("✅ Fraud training done")
    print(f"Saved: {model_path}")
    print(f"Gradient Boosting  AUC={gb_metrics['auc']:.3f}  PR-AUC={gb_metrics['pr_auc']:.3f}")
    print(f"Isolation Forest   AUC={iso_metrics['auc']:.3f}  PR-AUC={iso_metrics['pr_auc']:.3f}")
    print(f"Plafond théorique  AUC={oracle_metrics['auc']:.3f}  PR-AUC={oracle_metrics['pr_auc']:.3f}")
    print("fraud_rate:", fraud_rate)


if __name__ == "__main__":
    main()
