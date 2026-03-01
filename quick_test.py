"""Quick single query test with delay for rate limit reset."""
import time
import requests
import json

print("Waiting 60 seconds for rate limit reset...")
time.sleep(60)

print("Sending Test 1 query...")
r = requests.post(
    "http://localhost:8000/query",
    json={"query": "What is the total number of jobs reported, and where exactly is this stated?"},
    timeout=180,
)

data = r.json()
print(f"STATUS: {r.status_code}")
print(f"STEPS: {data.get('total_steps')}")
print(f"SOURCES: {data.get('sources')}")
print(f"ANSWER: {data.get('answer')}")
print("\nTRACES:")
for t in data.get("traces", []):
    step = t.get("step")
    ttype = t.get("type")
    tool = t.get("tool", "")
    args = str(t.get("args", ""))[:80]
    preview = str(t.get("result_preview", ""))[:200]
    print(f"  Step {step}: [{ttype}] {tool} {args}")
    if preview:
        print(f"    Preview: {preview}")
