"""Script de test pour reproduire l'Internal Server Error."""
import sys
import json
import requests

BASE = "http://localhost:8000"

print("=== Health ===")
r = requests.get(f"{BASE}/health")
print(json.dumps(r.json(), indent=2))

print("\n=== POST /api/match ===")
with open("samples/cv_sample.txt", "rb") as f:
    files = {"cv_file": ("cv_sample.txt", f, "text/plain")}
    data  = {"job_title": "Data Scientist", "country": "france"}
    try:
        r = requests.post(f"{BASE}/api/match", files=files, data=data, timeout=60)
        print(f"Status: {r.status_code}")
        print(json.dumps(r.json(), indent=2)[:2000])
    except Exception as e:
        print(f"Exception: {e}")
