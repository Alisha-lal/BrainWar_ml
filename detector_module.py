# detector_module.py
"""
ML Adapter: FastAPI service implementing:
- POST /ml/observe      (append-only training observations)
- POST /ml/score        (protected synchronous scoring)
- GET  /admin/ml/health (admin only)
- POST /admin/ml/retrain (admin only)
- GET  /metrics         (simple JSON metrics)
Persists model+scaler via joblib to ML_MODEL_PATH and writes audit log (JSONL).
"""

import os
import time
import json
import threading
import hashlib
from collections import deque
from typing import List, Optional
from fastapi import FastAPI, Header, HTTPException, Depends
from pydantic import BaseModel
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
import joblib
import logging

# ---------------- Configuration ----------------
ML_MODEL_PATH = os.getenv("ML_MODEL_PATH", "./models/isolation_forest.joblib")
ML_RETRAIN_INTERVAL_SEC = int(os.getenv("ML_RETRAIN_INTERVAL_SEC", "60"))
ML_MIN_TRAIN_SAMPLES = int(os.getenv("ML_MIN_TRAIN_SAMPLES", "50"))
ML_MAX_BUFFER = int(os.getenv("ML_MAX_BUFFER", "20000"))
ML_CONTAMINATION = float(os.getenv("ML_CONTAMINATION", "0.02"))
ML_API_KEY = os.getenv("ML_API_KEY", "ml-secret-key")
ADMIN_API_KEY = os.getenv("ADMIN_API_KEY", "admin-secret-key")
LOG_DIR = os.getenv("LOG_DIR", "./logs")
os.makedirs(LOG_DIR, exist_ok=True)
MODEL_DIR = os.path.dirname(ML_MODEL_PATH) or "./models"
os.makedirs(MODEL_DIR, exist_ok=True)

AUDIT_LOG_PATH = os.path.join(LOG_DIR, "audit.log")
MODEL_METADATA_PATH = os.path.join(MODEL_DIR, "model_metadata.json")

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("ml_adapter")

# ---------------- FastAPI App ----------------
app = FastAPI(title="ML Adapter (IsolationForest)")

# ---------------- Data Models ----------------
class ObserveModel(BaseModel):
    token: Optional[str] = None
    vector: List[float]
    timestamp: Optional[float] = None

class ScoreModel(BaseModel):
    token: Optional[str] = None
    vector: List[float]
    timestamp: Optional[float] = None

# ---------------- State ----------------
buffer = deque(maxlen=ML_MAX_BUFFER)
buffer_lock = threading.Lock()

model = None
scaler = None
trained = False
model_version = None
last_retrain_ts = None

metrics = {
    "ml_score_calls_total": 0,
    "ml_observations_total": 0,
    "ml_last_retrain_timestamp": 0,
}

THRESH_ALLOW = 70
THRESH_REAUTH = 40

# ---------------- Helpers ----------------
def require_api_key_header(expected_key_env_name: str):
    def dependency(x_api_key: str = Header(None)):
        expected = ML_API_KEY if expected_key_env_name == "ML_API_KEY" else ADMIN_API_KEY
        if x_api_key != expected:
            raise HTTPException(status_code=401, detail="Invalid API key")
    return dependency

def token_hash(token: Optional[str]) -> Optional[str]:
    return hashlib.sha256(token.encode()).hexdigest() if token else None

def persist_model(mdl, scl, meta):
    artifact = {"model": mdl, "scaler": scl, "meta": meta}
    joblib.dump(artifact, ML_MODEL_PATH)
    with open(MODEL_METADATA_PATH, "w") as f:
        json.dump(meta, f)
    logger.info(f"Saved model {meta['version']}")

def load_model():
    global model, scaler, trained, model_version, last_retrain_ts
    if os.path.exists(ML_MODEL_PATH):
        try:
            artifact = joblib.load(ML_MODEL_PATH)
            model = artifact["model"]
            scaler = artifact["scaler"]
            meta = artifact.get("meta", {})
            model_version = meta.get("version", f"local_{int(time.time())}")
            last_retrain_ts = meta.get("timestamp")
            trained = True
            logger.info(f"Loaded model {model_version}")
        except Exception as e:
            logger.exception("Failed to load model: %s", e)

def score_to_risk(decision_value: float) -> int:
    # Simple deterministic mapping: decision_value -> 0..100
    # decision_value usually around negative (anomaly) to positive
    try:
        risk = int(max(0, min(100, 50 + decision_value * 50)))
        return risk
    except Exception:
        return 50

def decide_action_from_risk(risk: int):
    if risk >= THRESH_ALLOW: return "allow"
    elif risk >= THRESH_REAUTH: return "require_reauth"
    else: return "block"

def append_audit(token_h, risk, action, features):
    entry = {
        "timestamp": time.time(),
        "token_hash": token_h,
        "risk_score": risk,
        "action": action,
        "model_version": model_version,
        "features": features,
    }
    with open(AUDIT_LOG_PATH, "a") as f:
        f.write(json.dumps(entry) + "\n")

# ---------------- Training ----------------
def retrain_model_force():
    global model, scaler, trained, model_version, last_retrain_ts
    with buffer_lock:
        if len(buffer) < ML_MIN_TRAIN_SAMPLES:
            raise RuntimeError(f"Not enough samples to train (have {len(buffer)}; need {ML_MIN_TRAIN_SAMPLES})")
        X = np.array(list(buffer))
    scl = StandardScaler()
    Xs = scl.fit_transform(X)
    mdl = IsolationForest(contamination=ML_CONTAMINATION, random_state=42, n_estimators=100)
    mdl.fit(Xs)
    ts = int(time.time())
    model_version = f"if_v1_{ts}"
    meta = {"version": model_version, "timestamp": ts, "sample_count": len(X), "contamination": ML_CONTAMINATION}
    persist_model(mdl, scl, meta)
    model = mdl
    scaler = scl
    trained = True
    last_retrain_ts = ts
    metrics["ml_last_retrain_timestamp"] = ts
    logger.info(f"Retrained model version {model_version} on {len(X)} samples")
    return meta

def retrain_loop():
    while True:
        time.sleep(ML_RETRAIN_INTERVAL_SEC)
        with buffer_lock:
            if len(buffer) >= ML_MIN_TRAIN_SAMPLES:
                try:
                    retrain_model_force()
                except Exception as e:
                    logger.exception("Retrain failed: %s", e)

threading.Thread(target=retrain_loop, daemon=True).start()
load_model()

# ---------------- Endpoints ----------------
@app.get("/health")
def health():
    with buffer_lock:
        n = len(buffer)
    return {"status": "ok", "trained": trained, "sample_count": n}

@app.post("/ml/observe")
def ml_observe(payload: ObserveModel):
    if not isinstance(payload.vector, list) or len(payload.vector) < 3:
        raise HTTPException(status_code=400, detail="vector must be a list with at least 3 numeric features")
    with buffer_lock:
        buffer.append(payload.vector)
        metrics["ml_observations_total"] = metrics.get("ml_observations_total", 0) + 1
    return {"status": "ok", "buffer_size": len(buffer)}

@app.post("/ml/score", dependencies=[Depends(require_api_key_header("ML_API_KEY"))])
def ml_score(payload: ScoreModel):
    metrics["ml_score_calls_total"] = metrics.get("ml_score_calls_total", 0) + 1
    if not trained or model is None or scaler is None:
        risk = 80
        action = decide_action_from_risk(risk)
        append_audit(token_hash(payload.token), risk, action, payload.vector)
        return {"risk_score": risk, "action": action, "model_version": model_version}
    try:
        X = np.array([payload.vector], dtype=float)
        Xs = scaler.transform(X)
        decision_val = model.decision_function(Xs)[0]
        risk = score_to_risk(decision_val)
        action = decide_action_from_risk(risk)
        append_audit(token_hash(payload.token), risk, action, payload.vector)
        return {"risk_score": risk, "action": action, "model_version": model_version}
    except Exception as e:
        logger.exception("Scoring error: %s", e)
        raise HTTPException(status_code=500, detail="scoring error")

@app.get("/admin/ml/health", dependencies=[Depends(require_api_key_header("ADMIN_API_KEY"))])
def admin_health():
    with buffer_lock:
        n = len(buffer)
    return {"trained": trained, "sample_count": n, "model_version": model_version, "last_retrain_ts": last_retrain_ts}

@app.post("/admin/ml/retrain", dependencies=[Depends(require_api_key_header("ADMIN_API_KEY"))])
def admin_retrain():
    meta = retrain_model_force()
    return {"status": "ok", "meta": meta}

@app.get("/metrics")
def get_metrics():
    with buffer_lock:
        metrics["ml_buffer_size"] = len(buffer)
    return metrics

# ---------------- Demo seeding ----------------
with buffer_lock:
    if len(buffer) < 10:
        for _ in range(50):
            buffer.append([float(np.random.randint(200, 600)), float(np.random.uniform(0.5, 10.0)), 1.0, 0.0])
logger.info("ML adapter started. Model loaded: %s", trained)

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
