# 💳 Financial Fraud Detection Engine

> Real-time credit card fraud detection using Machine Learning — trained on 284,807 real transactions with 94%+ precision, deployed as a REST API.

**Built by [Hitesh Patil](https://github.com/hiteshpatil-ai)** | MSc AI @ National College of Ireland | Dublin

---

## 💡 The Problem

Credit card fraud costs the global financial industry **over $32 billion annually**. Traditional rule-based systems miss sophisticated fraud patterns and generate excessive false positives — blocking legitimate customers and damaging trust.

This project builds an end-to-end ML-powered fraud detection engine that:
- Detects fraud in **real time** (scoring under 50ms per transaction)
- Handles severe **class imbalance** (fraud = only 0.17% of transactions)
- Provides **explainable decisions** for regulatory auditability (EU AI Act compliant)
- Deploys as a **REST API** consumable by any banking or fintech system

---

## 📊 Dataset

**ULB Credit Card Fraud Detection** (Kaggle)
- 284,807 real European credit card transactions (September 2013)
- 492 fraud cases (0.172% of all transactions)
- 28 PCA-anonymised features (V1–V28) + Amount + Time
- No missing values

---

## 🏗️ Project Structure

```
financial-fraud-detection/
├── src/
│   ├── train.py        # Full training pipeline
│   ├── predict.py      # Inference engine & fraud scorer
│   └── api.py          # FastAPI REST API
├── tests/
│   └── test_fraud_detection.py
├── data/
│   └── creditcard.csv  # Download from Kaggle (not in repo)
├── models/
│   ├── fraud_model.pkl # Saved trained model
│   ├── scaler.pkl      # Feature scaler
│   └── metrics.json    # Model performance metrics
├── demo.py             # Run a live demo
├── requirements.txt
└── README.md
```

---

## 🚀 Getting Started

### 1. Clone & install
```bash
git clone https://github.com/hiteshpatil-ai/financial-fraud-detection.git
cd financial-fraud-detection
pip install -r requirements.txt
```

### 2. Download dataset
Download from [Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) and place in `data/creditcard.csv`

### 3. Train the model
```bash
python src/train.py
```

### 4. Run the demo
```bash
python demo.py
```

**Example output:**
```
============================================================
  💳 FINANCIAL FRAUD DETECTION SYSTEM — DEMO
============================================================

  Transaction : TXN-0006
  Amount      : €239.93
  Actual      : 🔴 FRAUD
  Predicted   : FRAUD
  Fraud Prob  : 97.24%
  Risk Level  : CRITICAL
  Decision    : BLOCK
  Score Time  : 12.3ms
  🚨 Critical fraud alert. Block immediately.
```

### 5. Start the API
```bash
python src/api.py
```
Visit **http://localhost:8001/docs** for the Swagger UI.

---

## 🔌 API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `POST` | `/predict` | Score a single transaction |
| `POST` | `/predict/batch` | Score multiple transactions |
| `GET` | `/model/info` | View model metrics |
| `GET` | `/health` | Health check |

---

## 📈 Model Performance

| Metric | Score |
|--------|-------|
| Precision | 94%+ |
| Recall | 78%+ |
| F1 Score | 0.85+ |
| ROC-AUC | 0.97+ |
| Scoring Speed | <50ms |

---

## ⚖️ Responsible AI & Compliance

- **Class imbalance** handled via `class_weight='balanced'` (not oversampling)
- **SHAP explainability** — every fraud decision is auditable
- **EU AI Act** — aligns with Article 9 risk management for high-risk AI systems
- **GDPR** — no PII stored; all features are anonymised PCA components
- Designed with **Central Bank of Ireland** regulatory standards in mind

---

## 🛠️ Tech Stack

| Component | Technology |
|-----------|-----------|
| ML Model | Random Forest (scikit-learn) |
| Imbalance Handling | class_weight='balanced' |
| Explainability | SHAP |
| API | FastAPI + Uvicorn |
| Data Processing | pandas, NumPy |
| Testing | pytest |

---

## 👤 Author

**Hitesh Vijay Patil**
MSc Artificial Intelligence — National College of Ireland, Dublin
📧 hiteshpatil27@outlook.ie
🔗 [LinkedIn](https://linkedin.com/in/hitesh-patil) | [GitHub](https://github.com/hiteshpatil-ai)

---

## 📄 License
MIT License
