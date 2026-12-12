# Loan Risk Prediction (Deep Learning ANN)

A bank loan default risk prediction system trained on **252,000 applicant records** (`Loan Prediction.csv`). It uses a 3-layer **Artificial Neural Network (Keras/TensorFlow)** with a pre-fitted `StandardScaler` and `LabelEncoder` pipeline, served through both a **Flask** web interface and a **FastAPI** REST API (plus a pure-NumPy weight forward pass in `api/index.py` so it can deploy cleanly on Vercel).

## Screenshots & Model Results

| Applicant Form | Prediction & Recommendation |
| :---: | :---: |
| ![Loan Risk Assessment Form](images/home.png) | ![Loan Risk Prediction Result](images/prediction.png) |

| Model Benchmark | ROC Curve |
| :---: | :---: |
| ![Models Comparison](images/models_comparison.png) | ![ROC Curve](images/roc_curve.png) |

| Confusion Matrix | Correlation Matrix |
| :---: | :---: |
| ![Confusion Matrix](images/confusion_matrix.png) | ![Correlation Matrix](images/correlation_matrix.png) |

## Model architecture & selection

I compared three feedforward ANN architectures (ReLU hidden layers, Sigmoid output, Binary Cross-Entropy, Adam optimizer) on the imbalanced lending dataset (~87.7% non-defaulters vs. ~12.3% defaulters):

| Model | Layers | Accuracy | Precision | Recall | F1 |
| :--- | :--- | :---: | :---: | :---: | :---: |
| Model A | `16 → 1` | 87.70% | 1.0000 | 0.0002 | 0.0003 |
| Model B | `16 → 8 → 1` | 87.68% | 0.4242 | 0.0045 | 0.0089 |
| **Model C (Selected)** | `32 → 16 → 8 → 1` | **87.66%** | **0.4798** | **0.0345** | **0.0644** |

Even though all three sit around ~87.7% accuracy, Model A basically predicts non-default for almost everyone, while Model C catches significantly more actual defaults (higher recall and F1), which matters much more for credit risk.

## What's in the repo

- `Loan_Risk_Prediction.ipynb` — Full 15-phase notebook (EDA, preprocessing, ANN training, evaluation, and exports)
- `app.py` & `templates/index.html` — Flask web UI (uses Keras locally, or falls back to `model_weights.json` via NumPy)
- `fastapi_app.py` — FastAPI REST service (`/health`, `/metadata`, `/predict`, `/predict/batch`, Swagger UI at `/docs`)
- `api/index.py` & `vercel.json` — Lightweight Vercel serverless setup using `model_weights.json`, `scaler_params.json`, and `encoder_mappings.json`
- `test_customers.py` — 10-customer empirical test suite saving results to `documentation/test_results_10_customers.json`
- `database/schema.sql` — MySQL schema for applicants, loan requests, prediction logs, and underwriting decisions
- `tests/test_api.py` — Automated pytest checks for Flask, Vercel, and FastAPI endpoints

## Running locally

```bash
git clone https://github.com/aleezaumer46/Loan-Risk-Prediction.git
cd Loan-Risk-Prediction
python -m venv venv
venv\Scripts\activate   # on macOS/Linux: source venv/bin/activate
pip install -r requirements-deeplearning.txt
```

Start the Flask web app (`http://127.0.0.1:5000`):

```bash
python app.py
```

Or start the FastAPI service (`http://127.0.0.1:8000/docs`):

```bash
uvicorn fastapi_app:app --host 127.0.0.1 --port 8000
```

## Tests

```bash
python test_customers.py
pytest -v
```
