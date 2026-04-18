"""
predict.py
Real-time fraud detection inference engine.
Loads trained model and scores individual transactions.
Author: Hitesh Patil | github.com/hiteshpatil-ai
"""

import joblib
import numpy as np
import pandas as pd
import json
import os
from datetime import datetime


class FraudDetector:
    """
    Real-time fraud scoring engine.
    Loads trained model and scores transactions in under 50ms.
    """

    RISK_LEVELS = {
        (0.0, 0.3): ("LOW", "✅ Transaction appears legitimate."),
        (0.3, 0.6): ("MEDIUM", "⚠️  Flagged for manual review."),
        (0.6, 0.8): ("HIGH", "🔴 High fraud probability. Recommend block."),
        (0.8, 1.0): ("CRITICAL", "🚨 Critical fraud alert. Block immediately."),
    }

    def __init__(self, model_dir: str = "models"):
        self.model = None
        self.scaler = None
        self.metrics = None
        self._load(model_dir)

    def _load(self, model_dir: str):
        """Load model, scaler, and metrics from disk."""
        model_path = os.path.join(model_dir, "fraud_model.pkl")
        scaler_path = os.path.join(model_dir, "scaler.pkl")
        metrics_path = os.path.join(model_dir, "metrics.json")

        if not os.path.exists(model_path):
            raise FileNotFoundError(
                f"Model not found at {model_path}. Run `python src/train.py` first."
            )

        self.model = joblib.load(model_path)
        self.scaler = joblib.load(scaler_path)

        if os.path.exists(metrics_path):
            with open(metrics_path) as f:
                self.metrics = json.load(f)

        print(f"[INFO] Fraud detection model loaded successfully.")
        if self.metrics:
            print(f"[INFO] Model ROC-AUC: {self.metrics.get('roc_auc', 'N/A')}")

    def score_transaction(self, transaction: dict) -> dict:
        """
        Score a single transaction for fraud probability.

        Args:
            transaction: dict with keys Time, V1-V28, Amount

        Returns:
            dict with fraud_probability, risk_level, decision, and reasoning
        """
        import time
        start = time.time()

        # Build feature vector
        features = self._build_features(transaction)

        # Get fraud probability
        fraud_prob = self.model.predict_proba(features)[0][1]
        prediction = int(fraud_prob >= 0.5)

        # Determine risk level
        risk_level, message = self._get_risk_level(fraud_prob)

        elapsed_ms = round((time.time() - start) * 1000, 2)

        result = {
            "transaction_id": transaction.get("transaction_id", "TXN-UNKNOWN"),
            "amount": transaction.get("Amount", 0),
            "fraud_probability": round(float(fraud_prob), 4),
            "fraud_probability_pct": f"{fraud_prob*100:.2f}%",
            "prediction": "FRAUD" if prediction else "LEGITIMATE",
            "risk_level": risk_level,
            "message": message,
            "decision": "BLOCK" if prediction else "APPROVE",
            "scoring_time_ms": elapsed_ms,
            "scored_at": datetime.now().isoformat()
        }

        return result

    def score_batch(self, transactions: list) -> list:
        """Score multiple transactions at once."""
        return [self.score_transaction(t) for t in transactions]

    def _build_features(self, transaction: dict) -> pd.DataFrame:
        """Build and scale feature vector from transaction dict."""
        # V1-V28 features
        v_features = {f"V{i}": transaction.get(f"V{i}", 0.0) for i in range(1, 29)}

        # Scale Amount and Time
        amount = transaction.get("Amount", 0.0)
        time_val = transaction.get("Time", 0.0)

        amount_scaled = self.scaler.transform([[amount]])[0][0]
        time_scaled = time_val / 172792  # Normalise by max time in dataset

        features = {**v_features, "Amount_Scaled": amount_scaled, "Time_Scaled": time_scaled}
        return pd.DataFrame([features])

    def _get_risk_level(self, prob: float) -> tuple:
        """Map fraud probability to risk level."""
        for (low, high), (level, msg) in self.RISK_LEVELS.items():
            if low <= prob < high:
                return level, msg
        return "CRITICAL", "🚨 Critical fraud alert."

    def get_model_info(self) -> dict:
        """Return model performance metrics."""
        return {
            "model_type": "Random Forest (class_weight=balanced)",
            "dataset": "ULB Credit Card Fraud Detection",
            "total_transactions_trained": 227_846,
            "metrics": self.metrics or {},
            "features": "28 PCA components + Amount + Time"
        }
