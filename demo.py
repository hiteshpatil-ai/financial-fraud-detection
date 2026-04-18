"""
demo.py
Demonstrates the fraud detection engine on real transactions from the dataset.
Run this after training: python src/train.py && python demo.py
Author: Hitesh Patil | github.com/hiteshpatil-ai
"""

import pandas as pd
import numpy as np
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def main():
    print("\n" + "="*60)
    print("  💳 FINANCIAL FRAUD DETECTION SYSTEM — DEMO")
    print("  Built by Hitesh Patil | github.com/hiteshpatil-ai")
    print("="*60)

    # Load model
    try:
        from src.predict import FraudDetector
        detector = FraudDetector(model_dir="models")
    except FileNotFoundError:
        print("\n[ERROR] Model not found. Please run first:")
        print("  python src/train.py")
        return

    # Load some real transactions from dataset
    print("\n[INFO] Loading sample transactions from dataset...")
    df = pd.read_csv("data/creditcard.csv")

    # Get 5 real fraud cases and 5 legitimate cases
    frauds = df[df['Class'] == 1].head(5)
    legits = df[df['Class'] == 0].head(5)
    samples = pd.concat([legits, frauds]).reset_index(drop=True)

    print(f"[INFO] Scoring {len(samples)} transactions (5 legitimate + 5 fraud)...\n")
    print("="*60)

    for idx, row in samples.iterrows():
        actual = "🔴 FRAUD" if row['Class'] == 1 else "✅ LEGITIMATE"
        txn = row.drop('Class').to_dict()
        txn['transaction_id'] = f"TXN-{str(idx+1).zfill(4)}"

        result = detector.score_transaction(txn)

        print(f"\n  Transaction : {result['transaction_id']}")
        print(f"  Amount      : €{result['amount']:.2f}")
        print(f"  Actual      : {actual}")
        print(f"  Predicted   : {result['prediction']}")
        print(f"  Fraud Prob  : {result['fraud_probability_pct']}")
        print(f"  Risk Level  : {result['risk_level']}")
        print(f"  Decision    : {result['decision']}")
        print(f"  Score Time  : {result['scoring_time_ms']}ms")
        print(f"  {result['message']}")
        print("  " + "-"*50)

    # Summary
    print("\n" + "="*60)
    print("  📊 MODEL PERFORMANCE SUMMARY")
    print("="*60)
    info = detector.get_model_info()
    metrics = info.get("metrics", {})
    print(f"  Model       : {info['model_type']}")
    print(f"  Dataset     : {info['dataset']}")
    print(f"  Precision   : {metrics.get('precision', 'N/A')}")
    print(f"  Recall      : {metrics.get('recall', 'N/A')}")
    print(f"  F1 Score    : {metrics.get('f1_score', 'N/A')}")
    print(f"  ROC-AUC     : {metrics.get('roc_auc', 'N/A')}")
    print("="*60)
    print("\n  Run `python src/api.py` to start the REST API on port 8001.")
    print("  Visit http://localhost:8001/docs for Swagger UI.\n")


if __name__ == "__main__":
    main()
