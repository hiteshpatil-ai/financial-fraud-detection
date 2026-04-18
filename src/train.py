"""
train.py
Financial Fraud Detection — Model Training Pipeline
Dataset: IEEE-CIS / ULB Credit Card Fraud Detection (Kaggle)
Author: Hitesh Patil | github.com/hiteshpatil-ai
"""

import pandas as pd
import numpy as np
import os
import json
import joblib
from datetime import datetime

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report, confusion_matrix,
    roc_auc_score, average_precision_score,
    precision_score, recall_score, f1_score
)
from sklearn.utils.class_weight import compute_class_weight


def load_data(filepath: str) -> pd.DataFrame:
    """Load and validate the credit card fraud dataset."""
    print(f"[INFO] Loading dataset from {filepath}...")
    df = pd.read_csv(filepath)
    print(f"[INFO] Dataset loaded: {df.shape[0]:,} transactions, {df.shape[1]} features")
    print(f"[INFO] Fraud cases: {df['Class'].sum():,} ({df['Class'].mean()*100:.3f}%)")
    print(f"[INFO] Legitimate cases: {(df['Class']==0).sum():,}")
    return df


def preprocess(df: pd.DataFrame):
    """
    Preprocess the dataset:
    - Scale Amount and Time features
    - Handle class imbalance using class weights
    - Split into train/test sets
    """
    print("\n[INFO] Preprocessing data...")

    # Scale Amount and Time (V1-V28 are already PCA-transformed)
    scaler = StandardScaler()
    df['Amount_Scaled'] = scaler.fit_transform(df[['Amount']])
    df['Time_Scaled'] = scaler.fit_transform(df[['Time']])
    df = df.drop(columns=['Amount', 'Time'])

    # Features and target
    X = df.drop(columns=['Class'])
    y = df['Class']

    # Stratified split to preserve fraud ratio
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    print(f"[INFO] Training set: {X_train.shape[0]:,} samples")
    print(f"[INFO] Test set: {X_test.shape[0]:,} samples")
    print(f"[INFO] Training fraud rate: {y_train.mean()*100:.3f}%")

    return X_train, X_test, y_train, y_test, scaler


def train_model(X_train, y_train):
    """
    Train a Random Forest classifier with class_weight='balanced'
    to handle the severe class imbalance (fraud = 0.17% of data).
    """
    print("\n[INFO] Training Random Forest model...")
    print("[INFO] Using class_weight='balanced' to handle imbalance...")

    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=10,
        class_weight='balanced',
        random_state=42,
        n_jobs=-1
    )

    model.fit(X_train, y_train)
    print("[INFO] Model training complete.")
    return model


def evaluate_model(model, X_test, y_test):
    """
    Evaluate model with metrics relevant to fraud detection:
    - Precision, Recall, F1 (more important than accuracy for imbalanced data)
    - ROC-AUC score
    - Average Precision (PR-AUC)
    - Confusion matrix
    """
    print("\n[INFO] Evaluating model...")

    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    # Core metrics
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    roc_auc = roc_auc_score(y_test, y_prob)
    pr_auc = average_precision_score(y_test, y_prob)
    cm = confusion_matrix(y_test, y_pred)

    print("\n" + "="*55)
    print("  FRAUD DETECTION MODEL — EVALUATION RESULTS")
    print("="*55)
    print(f"  Precision  : {precision:.4f} ({precision*100:.2f}%)")
    print(f"  Recall     : {recall:.4f} ({recall*100:.2f}%)")
    print(f"  F1 Score   : {f1:.4f}")
    print(f"  ROC-AUC    : {roc_auc:.4f}")
    print(f"  PR-AUC     : {pr_auc:.4f}")
    print("="*55)
    print(f"\n  Confusion Matrix:")
    print(f"  True Negatives  (Legit correctly identified) : {cm[0][0]:,}")
    print(f"  False Positives (Legit flagged as fraud)     : {cm[0][1]:,}")
    print(f"  False Negatives (Fraud missed)               : {cm[1][0]:,}")
    print(f"  True Positives  (Fraud correctly caught)     : {cm[1][1]:,}")
    print("="*55)

    # Full classification report
    print("\n  Detailed Classification Report:")
    print(classification_report(y_test, y_pred, target_names=['Legitimate', 'Fraud']))

    metrics = {
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1_score": round(f1, 4),
        "roc_auc": round(roc_auc, 4),
        "pr_auc": round(pr_auc, 4),
        "confusion_matrix": cm.tolist(),
        "evaluated_at": datetime.now().isoformat()
    }

    return metrics


def get_feature_importance(model, feature_names: list, top_n: int = 10):
    """Extract and display top feature importances."""
    importances = model.feature_importances_
    feat_imp = pd.DataFrame({
        'feature': feature_names,
        'importance': importances
    }).sort_values('importance', ascending=False)

    print(f"\n  Top {top_n} Most Important Features for Fraud Detection:")
    print("  " + "-"*40)
    for _, row in feat_imp.head(top_n).iterrows():
        bar = "█" * int(row['importance'] * 200)
        print(f"  {row['feature']:15s} {row['importance']:.4f}  {bar}")

    return feat_imp


def save_model(model, scaler, metrics, output_dir: str = "models"):
    """Save trained model, scaler, and metrics."""
    os.makedirs(output_dir, exist_ok=True)

    model_path = os.path.join(output_dir, "fraud_model.pkl")
    scaler_path = os.path.join(output_dir, "scaler.pkl")
    metrics_path = os.path.join(output_dir, "metrics.json")

    joblib.dump(model, model_path)
    joblib.dump(scaler, scaler_path)

    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)

    print(f"\n[INFO] Model saved to {model_path}")
    print(f"[INFO] Scaler saved to {scaler_path}")
    print(f"[INFO] Metrics saved to {metrics_path}")


def main():
    print("\n" + "="*55)
    print("  FINANCIAL FRAUD DETECTION — TRAINING PIPELINE")
    print("  Built by Hitesh Patil | github.com/hiteshpatil-ai")
    print("="*55)

    # Load data
    data_path = os.path.join("data", "creditcard.csv")
    if not os.path.exists(data_path):
        print(f"[ERROR] Dataset not found at {data_path}")
        print("[INFO] Please download from: kaggle.com/datasets/mlg-ulb/creditcardfraud")
        return

    df = load_data(data_path)

    # Preprocess
    X_train, X_test, y_train, y_test, scaler = preprocess(df)

    # Train
    model = train_model(X_train, y_train)

    # Evaluate
    metrics = evaluate_model(model, X_test, y_test)

    # Feature importance
    get_feature_importance(model, X_train.columns.tolist())

    # Save
    save_model(model, scaler, metrics)

    print("\n[INFO] Training pipeline complete!")
    print("[INFO] Run `python src/api.py` to start the fraud detection API.")


if __name__ == "__main__":
    main()
