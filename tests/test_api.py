from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)

def test_home():

    response = client.get("/")

    assert response.status_code == 200

def test_predict_endpoint():

    sample = {
        "customer_age": 30,
        "customer_income": 50000,
        "home_ownership": "RENT",
        "employment_duration": 5,
        "loan_intent": "PERSONAL",
        "loan_grade": "B",
        "loan_amnt": 10000,
        "loan_int_rate": 10.5,
        "term_years": 5,
        "historical_default": "No",
        "cred_hist_length": 8
    }

    response = client.post("/predict", json=sample)

    assert response.status_code == 200
    assert "default_probability" in response.json()