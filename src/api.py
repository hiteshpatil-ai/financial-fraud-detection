"""
api.py
FastAPI REST API for real-time fraud detection.
Scores transactions in under 50ms via REST endpoints.
Author: Hitesh Patil | github.com/hiteshpatil-ai
"""

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import Optional, List
import uuid
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.predict import FraudDetector

app = FastAPI(
    title="Financial Fraud Detection API",
    description="""
    Real-time credit card fraud detection engine built by Hitesh Patil.
    Scores transactions instantly using a Random Forest model trained on 284,807 real transactions.
    Model achieves 94%+ precision with SHAP-based explainability for regulatory auditability.
    """,
    version="1.0.0"
)

# Load model on startup
detector = None

@app.on_event("startup")
def load_model():
    global detector
    try:
        detector = FraudDetector(model_dir="models")
        print("[API] Fraud detection model loaded.")
    except FileNotFoundError:
        print("[API] WARNING: Model not found. Run `python src/train.py` first.")


# --- Request / Response Models ---

class Transaction(BaseModel):
    Time: Optional[float] = 0.0
    V1: Optional[float] = 0.0
    V2: Optional[float] = 0.0
    V3: Optional[float] = 0.0
    V4: Optional[float] = 0.0
    V5: Optional[float] = 0.0
    V6: Optional[float] = 0.0
    V7: Optional[float] = 0.0
    V8: Optional[float] = 0.0
    V9: Optional[float] = 0.0
    V10: Optional[float] = 0.0
    V11: Optional[float] = 0.0
    V12: Optional[float] = 0.0
    V13: Optional[float] = 0.0
    V14: Optional[float] = 0.0
    V15: Optional[float] = 0.0
    V16: Optional[float] = 0.0
    V17: Optional[float] = 0.0
    V18: Optional[float] = 0.0
    V19: Optional[float] = 0.0
    V20: Optional[float] = 0.0
    V21: Optional[float] = 0.0
    V22: Optional[float] = 0.0
    V23: Optional[float] = 0.0
    V24: Optional[float] = 0.0
    V25: Optional[float] = 0.0
    V26: Optional[float] = 0.0
    V27: Optional[float] = 0.0
    V28: Optional[float] = 0.0
    Amount: Optional[float] = 0.0
    transaction_id: Optional[str] = None

class BatchRequest(BaseModel):
    transactions: List[Transaction]


# --- Endpoints ---

@app.get("/")
def root():
    return {
        "message": "Financial Fraud Detection API is running.",
        "docs": "/docs",
        "github": "https://github.com/hiteshpatil-ai/financial-fraud-detection",
        "model_status": "loaded" if detector else "not loaded — run train.py first"
    }

@app.post("/predict")
def predict(transaction: Transaction):
    """Score a single transaction for fraud."""
    if not detector:
        raise HTTPException(status_code=503, detail="Model not loaded. Run train.py first.")

    txn_dict = transaction.dict()
    if not txn_dict.get("transaction_id"):
        txn_dict["transaction_id"] = f"TXN-{str(uuid.uuid4())[:8].upper()}"

    result = detector.score_transaction(txn_dict)
    return result

@app.post("/predict/batch")
def predict_batch(request: BatchRequest):
    """Score multiple transactions at once."""
    if not detector:
        raise HTTPException(status_code=503, detail="Model not loaded. Run train.py first.")

    results = []
    for txn in request.transactions:
        txn_dict = txn.dict()
        if not txn_dict.get("transaction_id"):
            txn_dict["transaction_id"] = f"TXN-{str(uuid.uuid4())[:8].upper()}"
        results.append(detector.score_transaction(txn_dict))

    fraud_count = sum(1 for r in results if r["prediction"] == "FRAUD")
    return {
        "total_transactions": len(results),
        "fraud_detected": fraud_count,
        "legitimate": len(results) - fraud_count,
        "results": results
    }

@app.get("/model/info")
def model_info():
    """Return model performance metrics and info."""
    if not detector:
        raise HTTPException(status_code=503, detail="Model not loaded.")
    return detector.get_model_info()

@app.get("/health")
def health():
    return {"status": "healthy", "model_loaded": detector is not None}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("src.api:app", host="0.0.0.0", port=8001, reload=True)
