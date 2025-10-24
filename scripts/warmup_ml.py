# scripts/warmup_ml.py
import requests, time
URL = "http://127.0.0.1:8000/ml/observe"

for i in range(300):
    v = [float(300 + (i % 50)), max(0.1, float((i % 5) + 0.5)), 1.0, 0.0]
    r = requests.post(URL, json={"vector": v, "timestamp": time.time()})
    print(r.status_code, r.text)
    time.sleep(0.01)
print("done")
