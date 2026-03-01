"""
Resilient test runner for the 3 evaluation queries.
Runs each query ONE AT A TIME with generous delays to respect free tier rate limits.
Usage: python run_tests.py
"""
import time
import requests
import json
import os
import sys

BASE_URL = "http://localhost:8000"
DELAY_BETWEEN_TESTS = 60  # seconds between queries (ensures TPM quota resets)

TEST_QUERIES = [
    {
        "id": "test_1_verification",
        "query": "What is the total number of jobs reported, and where exactly is this stated?",
        "description": "The Verification Challenge",
    },
    {
        "id": "test_2_data_synthesis",
        "query": "Compare the concentration of 'Pure-Play' cybersecurity firms in the South-West against the National Average.",
        "description": "The Data Synthesis Challenge",
    },
    {
        "id": "test_3_forecasting",
        "query": "Based on our 2022 baseline and the stated 2030 job target, what is the required compound annual growth rate (CAGR) to hit that goal?",
        "description": "The Forecasting Challenge",
    },
]


def run_single_test(test, index):
    print(f"\n{'='*70}")
    print(f"  TEST {index+1}/3: {test['description']}")
    print(f"  QUERY: {test['query']}")
    print(f"{'='*70}")

    start = time.time()
    try:
        r = requests.post(
            f"{BASE_URL}/query",
            json={"query": test["query"]},
            timeout=300,
        )
    except Exception as e:
        print(f"  [FAIL] Request error: {e}")
        return {"test_id": test["id"], "error": str(e), "elapsed": time.time() - start}

    elapsed = time.time() - start

    if r.status_code != 200:
        print(f"  [FAIL] HTTP {r.status_code}: {r.text[:300]}")
        return {"test_id": test["id"], "error": r.text[:300], "elapsed": elapsed}

    data = r.json()
    print(f"\n  [OK] Completed in {elapsed:.1f}s ({data['total_steps']} agent steps)")
    print(f"  [PAGES] Citations: {data['citations']}")
    print(f"\n  [ANSWER]:")
    print(f"  {'-'*60}")
    for line in data["answer"].split("\n"):
        print(f"  {line}")
    print(f"  {'-'*60}")

    print(f"\n  [TRACE]:")
    for t in data.get("trace", []):
        step = t.get("step", "?")
        ttype = t.get("type", "?")
        if ttype == "tool_call":
            tool = t.get("tool", "?")
            args = json.dumps(t.get("args", {}))[:80]
            print(f"    Step {step}: [TOOL] {tool}({args})")
        elif ttype == "final_answer":
            print(f"    Step {step}: [DONE] Final answer")
        elif ttype == "error":
            print(f"    Step {step}: [ERR] {str(t.get('content',''))[:80]}")

    data["test_id"] = test["id"]
    data["elapsed_seconds"] = elapsed
    return data


def main():
    print("\n" + "=" * 70)
    print("  AUTONOMOUS INTELLIGENCE SYSTEM -- EVALUATION")
    print("  Cyber Ireland 2022 Report")
    print("=" * 70)

    # Health check
    try:
        h = requests.get(f"{BASE_URL}/health", timeout=60)
        hd = h.json()
        print(f"\n  [OK] System online | Chunks: {hd.get('text_chunks','?')}T + {hd.get('table_chunks','?')}T | Model: {hd.get('model','?')}")
    except Exception as e:
        print(f"\n  [FAIL] Cannot connect: {e}")
        print(f"  Start the server: uvicorn app:app --port 8000")
        sys.exit(1)

    results = []
    for i, test in enumerate(TEST_QUERIES):
        if i > 0:
            print(f"\n  [WAIT] Waiting {DELAY_BETWEEN_TESTS}s for rate limit cooldown...")
            time.sleep(DELAY_BETWEEN_TESTS)
        result = run_single_test(test, i)
        results.append(result)

    # Save
    os.makedirs("logs", exist_ok=True)
    path = os.path.join("logs", "test_results.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    print(f"\n{'='*70}")
    print(f"  ALL TESTS COMPLETE -- Saved to {path}")
    print(f"{'='*70}\n")


if __name__ == "__main__":
    main()
