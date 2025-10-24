# run_demo.py
# Sends demo payloads to the detector's /ingest endpoint

import requests, time, json

URL = "http://127.0.0.1:8000/ingest"

def post(payload):
    r = requests.post(URL, json=payload, timeout=5)
    print("->", payload.get("sender_token"), payload.get("padded_size"), "=>", r.json())

def normal(sender="alpha1"):
    post({
        "timestamp": time.time(),
        "sender_token": sender,
        "group_id": "Alpha Ops",
        "padded_size": 300,
        "interval_since_last": 2.0
    })

def unauthorized(sender="alpha1"):
    post({
        "timestamp": time.time(),
        "sender_token": sender,
        "group_id": "Alpha Ops",
        "padded_size": 300,
        "interval_since_last": 0.1,
        "failed_signature": True,
        "new_device": True
    })

def replay_attack(sender="alpha1"):
    post({
        "timestamp": time.time(),
        "sender_token": sender,
        "group_id": "Alpha Ops",
        "padded_size": 10000,
        "interval_since_last": 0.5,
        "replay": True
    })

def bursty(sender="alpha1"):
    # many small messages quickly
    for i in range(12):
        post({
            "timestamp": time.time(),
            "sender_token": sender,
            "group_id": "Alpha Ops",
            "padded_size": 400,
            "interval_since_last": 0.05
        })
        time.sleep(0.05)

def device_compromise(sender="alpha1"):
    post({
        "timestamp": time.time(),
        "sender_token": sender,
        "group_id": "Alpha Ops",
        "padded_size": 2000,
        "interval_since_last": 0.05,
        "failed_signature": True,
        "access_from_multiple_ips": True
    })

if __name__ == "__main__":
    print("Running demo sequence (will send several payloads)...")
    normal()
    time.sleep(0.5)
    unauthorized()
    time.sleep(0.5)
    replay_attack()
    time.sleep(0.5)
    bursty()
    time.sleep(0.5)
    device_compromise()
    print("Demo complete.")
