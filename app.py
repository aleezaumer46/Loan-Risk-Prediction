import os
import json
import numpy as np
from flask import Flask, render_template, request

# Base directory for relative file paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

app = Flask(
    __name__,
    template_folder=os.path.join(BASE_DIR, "templates"),
    static_folder=os.path.join(BASE_DIR, "static")
)

# ---------------------------------------------------------------------------
# 1. Load Dropdown Options (Cached JSON preferred, fallback to CSV)
# ---------------------------------------------------------------------------
dropdown_file = os.path.join(BASE_DIR, "dropdown_options.json")
if os.path.exists(dropdown_file):
    with open(dropdown_file, "r", encoding="utf-8") as f:
        options = json.load(f)
    professions = options["professions"]
    cities = options["cities"]
    states = options["states"]
    house_ownerships = options["house_ownerships"]
    car_ownerships = options["car_ownerships"]
    marital_statuses = options["marital_statuses"]
else:
    import pandas as pd
    df = pd.read_csv(os.path.join(BASE_DIR, "Loan Prediction.csv"), encoding="latin1")
    professions = sorted(df["Profession"].unique())
    cities = sorted(df["CITY"].unique())
    states = sorted(df["STATE"].unique())
    house_ownerships = sorted(df["House_Ownership"].unique())
    car_ownerships = sorted(df["Car_Ownership"].unique())
    marital_statuses = sorted(df["Married/Single"].unique())

# ---------------------------------------------------------------------------
# 2. Load Model & Preprocessing Artifacts
# ---------------------------------------------------------------------------
# Try TensorFlow Keras first if available
USE_KERAS = False
model = None
keras_path = os.path.join(BASE_DIR, "loan_risk_ann.keras")

if os.path.exists(keras_path):
    try:
        from tensorflow.keras.models import load_model
        model = load_model(keras_path)
        USE_KERAS = True
    except Exception:
        USE_KERAS = False

# Load lightweight exact-match weights for NumPy serverless engine
w0, b0, w1, b1, w2, b2, w3, b3 = (None,) * 8
weights_path = os.path.join(BASE_DIR, "model_weights.json")
if os.path.exists(weights_path):
    with open(weights_path, "r", encoding="utf-8") as f:
        w_data = json.load(f)
    w0, b0 = np.array(w_data["w_0"]), np.array(w_data["b_0"])
    w1, b1 = np.array(w_data["w_1"]), np.array(w_data["b_1"])
    w2, b2 = np.array(w_data["w_2"]), np.array(w_data["b_2"])
    w3, b3 = np.array(w_data["w_3"]), np.array(w_data["b_3"])

# Scaler
scaler = None
scaler_mean = None
scaler_scale = None
scaler_path = os.path.join(BASE_DIR, "scaler.pkl")
if os.path.exists(scaler_path):
    try:
        import joblib
        scaler = joblib.load(scaler_path)
    except Exception:
        scaler = None

scaler_params_path = os.path.join(BASE_DIR, "scaler_params.json")
if os.path.exists(scaler_params_path):
    with open(scaler_params_path, "r", encoding="utf-8") as f:
        s_data = json.load(f)
    scaler_mean = np.array(s_data["mean"], dtype=float)
    scaler_scale = np.array(s_data["scale"], dtype=float)

# Label Encoders
label_encoders = None
encoder_mappings = None
encoders_path = os.path.join(BASE_DIR, "label_encoders.pkl")
if os.path.exists(encoders_path):
    try:
        import joblib
        label_encoders = joblib.load(encoders_path)
    except Exception:
        label_encoders = None

encoder_mappings_path = os.path.join(BASE_DIR, "encoder_mappings.json")
if os.path.exists(encoder_mappings_path):
    with open(encoder_mappings_path, "r", encoding="utf-8") as f:
        encoder_mappings = json.load(f)


def compute_prediction(form_data):
    """Computes loan default probability using Keras or exact-match NumPy forward pass."""
    # Feature vector ordering matching training:
    # 0: Income, 1: Age, 2: Experience, 3: Married/Single, 4: House_Ownership, 5: Car_Ownership,
    # 6: Profession, 7: CITY, 8: STATE, 9: CURRENT_JOB_YRS, 10: CURRENT_HOUSE_YRS
    if label_encoders is not None and "Profession" in label_encoders:
        row = [
            form_data["Income"],
            form_data["Age"],
            form_data["Experience"],
            label_encoders["Married/Single"].transform([form_data["Married/Single"]])[0],
            label_encoders["House_Ownership"].transform([form_data["House_Ownership"]])[0],
            label_encoders["Car_Ownership"].transform([form_data["Car_Ownership"]])[0],
            label_encoders["Profession"].transform([form_data["Profession"]])[0],
            label_encoders["CITY"].transform([form_data["CITY"]])[0],
            label_encoders["STATE"].transform([form_data["STATE"]])[0],
            form_data["CURRENT_JOB_YRS"],
            form_data["CURRENT_HOUSE_YRS"]
        ]
    elif encoder_mappings is not None:
        row = [
            form_data["Income"],
            form_data["Age"],
            form_data["Experience"],
            encoder_mappings["Married/Single"].get(form_data["Married/Single"], 0),
            encoder_mappings["House_Ownership"].get(form_data["House_Ownership"], 0),
            encoder_mappings["Car_Ownership"].get(form_data["Car_Ownership"], 0),
            encoder_mappings["Profession"].get(form_data["Profession"], 0),
            encoder_mappings["CITY"].get(form_data["CITY"], 0),
            encoder_mappings["STATE"].get(form_data["STATE"], 0),
            form_data["CURRENT_JOB_YRS"],
            form_data["CURRENT_HOUSE_YRS"]
        ]
    else:
        raise RuntimeError("No categorical encoders available.")

    x = np.array(row, dtype=float).reshape(1, -1)

    # Feature names
    feature_names = [
        "Income", "Age", "Experience", "Married/Single", "House_Ownership",
        "Car_Ownership", "Profession", "CITY", "STATE", "CURRENT_JOB_YRS", "CURRENT_HOUSE_YRS"
    ]

    # Scaling
    if scaler is not None and hasattr(scaler, "transform"):
        try:
            import pandas as pd
            df_x = pd.DataFrame(x, columns=feature_names)
            x_scaled = scaler.transform(df_x)
        except Exception:
            x_scaled = scaler.transform(x)
    elif scaler_mean is not None and scaler_scale is not None:
        x_scaled = (x - scaler_mean) / scaler_scale
    else:
        raise RuntimeError("No feature scaler available.")

    # Model inference
    if USE_KERAS and model is not None:
        prob = float(model.predict(x_scaled, verbose=0)[0][0])
    elif w0 is not None:
        # Exact-match 3-layer ANN forward pass:
        # Layer 1: Dense(32, relu)
        h1 = np.maximum(0, np.dot(x_scaled, w0) + b0)
        # Layer 2: Dense(16, relu)
        h2 = np.maximum(0, np.dot(h1, w1) + b1)
        # Layer 3: Dense(8, relu)
        h3 = np.maximum(0, np.dot(h2, w2) + b2)
        # Layer 4: Dense(1, sigmoid)
        z = np.dot(h3, w3) + b3
        prob = float((1.0 / (1.0 + np.exp(-z)))[0][0])
    else:
        raise RuntimeError("No neural network model or weights available.")

    return prob


# ---------------------------------------------------------------------------
# 3. Web Routes
# ---------------------------------------------------------------------------
@app.route("/")
def home():
    return render_template(
        "index.html",
        professions=professions,
        cities=cities,
        states=states,
        house_ownerships=house_ownerships,
        car_ownerships=car_ownerships,
        marital_statuses=marital_statuses
    )


@app.route("/predict", methods=["POST"])
def predict():
    try:
        # Parse and sanitize inputs
        income = int(request.form["Income"])
        age = int(request.form["Age"])
        experience = int(request.form["Experience"])
        married = request.form["Married/Single"]
        house = request.form["House_Ownership"]
        car = request.form["Car_Ownership"]
        profession = request.form["Profession"]
        city = request.form["CITY"]
        state = request.form["STATE"]
        current_job = int(request.form["CURRENT_JOB_YRS"])
        current_house = int(request.form["CURRENT_HOUSE_YRS"])

        form_data = {
            "Income": income,
            "Age": age,
            "Experience": experience,
            "Married/Single": married,
            "House_Ownership": house,
            "Car_Ownership": car,
            "Profession": profession,
            "CITY": city,
            "STATE": state,
            "CURRENT_JOB_YRS": current_job,
            "CURRENT_HOUSE_YRS": current_house
        }

        # Predict probability
        prob = compute_prediction(form_data)

        is_high_risk = prob >= 0.5
        prediction = "High Risk" if is_high_risk else "Low Risk"
        risk_percentage = round(prob * 100, 2)
        confidence = round((prob if is_high_risk else (1.0 - prob)) * 100, 2)

        # Policy tiering
        if prob < 0.15:
            risk_tier = "Ultra Low Risk"
            recommendation = "Fast-track approval with prime interest rate."
        elif prob < 0.35:
            risk_tier = "Low Risk"
            recommendation = "Standard automated approval with standard terms."
        elif prob < 0.50:
            risk_tier = "Moderate Risk"
            recommendation = "Manual review recommended. Require collateral proof."
        elif prob < 0.70:
            risk_tier = "High Risk"
            recommendation = "High risk of default. Cap loan amount and verify income."
        else:
            risk_tier = "Critical Risk"
            recommendation = "Reject application or require strict cash collateral."

        return render_template(
            "index.html",
            prediction=prediction,
            confidence=confidence,
            risk_percentage=risk_percentage,
            probability=round(prob, 4),
            risk_tier=risk_tier,
            recommendation=recommendation,
            professions=professions,
            cities=cities,
            states=states,
            house_ownerships=house_ownerships,
            car_ownerships=car_ownerships,
            marital_statuses=marital_statuses,
            form_values=form_data
        )

    except Exception as e:
        return render_template(
            "index.html",
            error=str(e),
            professions=professions,
            cities=cities,
            states=states,
            house_ownerships=house_ownerships,
            car_ownerships=car_ownerships,
            marital_statuses=marital_statuses
        )


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)
