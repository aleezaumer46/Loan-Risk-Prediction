from fastapi.testclient import TestClient

from app import app as flask_app
from fastapi_app import app as fastapi_app


SAMPLE_APPLICANT = {
    "Income": 1303834,
    "Age": 23,
    "Experience": 3,
    "Married/Single": "single",
    "House_Ownership": "rented",
    "Car_Ownership": "no",
    "Profession": "Mechanical_engineer",
    "CITY": "Rewa",
    "STATE": "Madhya_Pradesh",
    "CURRENT_JOB_YRS": 3,
    "CURRENT_HOUSE_YRS": 13,
}


def test_flask_home_and_predict():
    client = flask_app.test_client()
    home_resp = client.get("/")
    assert home_resp.status_code == 200
    assert b"Apex Credit Bank" in home_resp.data

    pred_resp = client.post("/predict", data=SAMPLE_APPLICANT)
    assert pred_resp.status_code == 200
    assert b"Low Risk" in pred_resp.data


def test_fastapi_health_and_predict():
    with TestClient(fastapi_app) as client:
        health_resp = client.get("/health")
        assert health_resp.status_code == 200
        assert health_resp.json()["status"] == "healthy"

        pred_resp = client.post("/predict", json=SAMPLE_APPLICANT)
        assert pred_resp.status_code == 200
        body = pred_resp.json()
        assert body["prediction"] == "Low Risk"
        assert 0.0 <= body["probability"] <= 1.0
