# scripts/simulate_attack.py
import requests, time
OBS = "http://127.0.0.1:8000/ml/observe"
SCORE = "http://127.0.0.1:8000/ml/score"
HEADERS = {"X-API-KEY": "ml-secret-key"}

# anomalous example: very large padded_size + very fast interval + many recipients + device change
anom = [12000.0, 0.05, 10.0, 1.0]

# optionally publish it to the training buffer (for experiments)
requests.post(OBS, json={"vector": anom})
time.sleep(0.2)

r = requests.post(SCORE, json={"vector": anom}, headers=HEADERS)
print("score response:", r.status_code, r.text)
