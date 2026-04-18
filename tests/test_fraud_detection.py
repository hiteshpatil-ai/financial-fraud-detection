"""
test_fraud_detection.py
Unit tests for the fraud detection pipeline.
Author: Hitesh Patil | github.com/hiteshpatil-ai
"""

import pytest
import pandas as pd
import numpy as np
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def make_sample_transaction(fraud=False):
    """Create a sample transaction dict."""
    txn = {f"V{i}": np.random.randn() for i in range(1, 29)}
    txn["Time"] = 1000.0
    txn["Amount"] = 250.0 if not fraud else 1500.0
    txn["transaction_id"] = "TXN-TEST-001"
    if fraud:
        # Typical fraud pattern: negative V14, V12
        txn["V14"] = -10.0
        txn["V12"] = -8.0
        txn["V10"] = -7.0
    return txn


# --- Data Tests ---

def test_dataset_exists():
    assert os.path.exists("data/creditcard.csv"), "Dataset not found in data/"

def test_dataset_shape():
    df = pd.read_csv("data/creditcard.csv")
    assert df.shape[0] > 200000, "Dataset should have 200k+ rows"
    assert df.shape[1] == 31, "Dataset should have 31 columns"

def test_dataset_columns():
    df = pd.read_csv("data/creditcard.csv")
    assert "Class" in df.columns
    assert "Amount" in df.columns
    assert "Time" in df.columns
    for i in range(1, 29):
        assert f"V{i}" in df.columns

def test_fraud_ratio():
    df = pd.read_csv("data/creditcard.csv")
    fraud_ratio = df["Class"].mean()
    assert fraud_ratio < 0.002, "Fraud ratio should be less than 0.2%"
    assert fraud_ratio > 0.001, "Fraud ratio should be greater than 0.1%"

def test_no_missing_values():
    df = pd.read_csv("data/creditcard.csv")
    assert df.isnull().sum().sum() == 0, "Dataset should have no missing values"


# --- Training Tests ---

def test_train_pipeline():
    """Test that training pipeline runs without errors."""
    from src.train import load_data, preprocess, train_model, evaluate_model
    df = pd.read_csv("data/creditcard.csv").sample(5000, random_state=42)
    X_train, X_test, y_train, y_test, scaler = preprocess(df)
    assert X_train.shape[0] > 0
    assert X_test.shape[0] > 0
    model = train_model(X_train, y_train)
    assert model is not None
    metrics = evaluate_model(model, X_test, y_test)
    assert "precision" in metrics
    assert "recall" in metrics
    assert "roc_auc" in metrics

def test_preprocessing_scaling():
    from src.train import preprocess
    df = pd.read_csv("data/creditcard.csv").sample(1000, random_state=42)
    X_train, X_test, y_train, y_test, scaler = preprocess(df)
    assert "Amount_Scaled" in X_train.columns
    assert "Time_Scaled" in X_train.columns
    assert "Amount" not in X_train.columns
    assert "Time" not in X_train.columns

def test_stratified_split():
    from src.train import preprocess
    df = pd.read_csv("data/creditcard.csv")
    X_train, X_test, y_train, y_test, _ = preprocess(df)
    train_fraud_rate = y_train.mean()
    test_fraud_rate = y_test.mean()
    # Fraud rates should be similar (stratified split)
    assert abs(train_fraud_rate - test_fraud_rate) < 0.001


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
