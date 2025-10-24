# tests/test_ml_score.py
import requests
BASE = "http://127.0.0.1:8000"
HEADERS = {"X-API-KEY": "ml-secret-key"}

def test_health():
    r = requests.get(BASE + "/health")
    assert r.status_code == 200

def test_score_normal():
    body = {"vector": [300.0, 2.0, 1.0, 0.0]}
    r = requests.post(BASE + "/ml/score", json=body, headers=HEADERS)
    assert r.status_code == 200
    j = r.json()
    assert "risk_score" in j and "action" in j

def test_score_anomaly():
    body = {"vector": [12000.0, 0.05, 10.0, 1.0]}
    r = requests.post(BASE + "/ml/score", json=body, headers=HEADERS)
    assert r.status_code == 200
    j = r.json()
    assert "risk_score" in j and "action" in j
