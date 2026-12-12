from fastapi.testclient import TestClient

from api.index import app as vercel_app
from app import app as flask_app
from fastapi_app import app as fastapi_app


LOW_RISK_APPLICANT = {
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

HIGH_RISK_APPLICANT = {
    "Income": 6868118,
    "Age": 25,
    "Experience": 16,
    "Married/Single": "single",
    "House_Ownership": "rented",
    "Car_Ownership": "no",
    "Profession": "Secretary",
    "CITY": "Danapur",
    "STATE": "Bihar",
    "CURRENT_JOB_YRS": 13,
    "CURRENT_HOUSE_YRS": 13,
}


def test_flask_and_vercel_apps():
    for app_obj in (flask_app, vercel_app):
        client = app_obj.test_client()
        home_resp = client.get("/")
        assert home_resp.status_code == 200
        assert b"Apex Credit Bank" in home_resp.data

        pred_resp = client.post("/predict", data=LOW_RISK_APPLICANT)
        assert pred_resp.status_code == 200
        assert b"Low Risk" in pred_resp.data

        high_resp = client.post("/predict", data=HIGH_RISK_APPLICANT)
        assert high_resp.status_code == 200
        assert b"High Risk" in high_resp.data


def test_fastapi_endpoints_and_validation():
    with TestClient(fastapi_app) as client:
        assert client.get("/").status_code == 200
        health_resp = client.get("/health")
        assert health_resp.status_code == 200
        assert health_resp.json()["status"] == "healthy"

        meta_resp = client.get("/metadata")
        assert meta_resp.status_code == 200
        assert "professions" in meta_resp.json()

        pred_resp = client.post("/predict", json=LOW_RISK_APPLICANT)
        assert pred_resp.status_code == 200
        assert pred_resp.json()["prediction"] == "Low Risk"

        batch_resp = client.post(
            "/predict/batch",
            json={"applicants": [LOW_RISK_APPLICANT, HIGH_RISK_APPLICANT]},
        )
        assert batch_resp.status_code == 200
        batch_data = batch_resp.json()
        assert batch_data["total_processed"] == 2
        assert batch_data["high_risk_count"] == 1
        assert batch_data["low_risk_count"] == 1

        bad_applicant = {**LOW_RISK_APPLICANT, "Profession": "NonExistentJob"}
        err_resp = client.post("/predict", json=bad_applicant)
        assert err_resp.status_code == 422
