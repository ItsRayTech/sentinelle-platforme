"""
Tests du score de fraude et de la politique de décision.
"""
import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import IsolationForest

from app.services.ml_client import compute_fraud_score
from app.services.policy import apply_policy
from app.settings import settings


class _ProbaModel:
    """Faux modèle supervisé qui renvoie une probabilité fixe."""

    def __init__(self, p: float):
        self.p = p

    def predict_proba(self, X):
        return np.array([[1 - self.p, self.p]] * len(X))


def test_fraud_score_uses_predict_proba():
    Xf = pd.DataFrame([{"amount": 10.0}])
    assert compute_fraud_score(_ProbaModel(0.9), Xf) == pytest.approx(0.9)


def test_fraud_score_is_clipped():
    Xf = pd.DataFrame([{"amount": 10.0}])
    assert compute_fraud_score(_ProbaModel(1.2), Xf) == 1.0


def test_isolation_forest_score_never_reaches_alert_threshold():
    """
    Documente le bug corrigé : avec une Isolation Forest, sigmoid(-decision_function)
    reste proche de 0.5, même pour une transaction extrême. L'alerte fraude (seuil 0.85)
    ne pouvait donc jamais se déclencher.
    """
    rng = np.random.default_rng(0)
    X_train = pd.DataFrame({"amount": rng.normal(50, 10, 2000)})
    iso = IsolationForest(random_state=0).fit(X_train)

    extreme = pd.DataFrame({"amount": [100_000.0]})
    score = compute_fraud_score(iso, extreme)

    assert score < settings.fraud_alert_threshold


@pytest.mark.parametrize(
    "risk, fraud, expected",
    [
        (0.10, 0.95, "ALERT"),   # la fraude est prioritaire sur le crédit
        (0.80, 0.10, "REJECT"),
        (0.50, 0.10, "REVIEW"),
        (0.10, 0.10, "ACCEPT"),
    ],
)
def test_policy_decisions(risk, fraud, expected):
    assert apply_policy(risk, fraud).decision == expected
