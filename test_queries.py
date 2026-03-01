"""Test script - runs the three evaluation queries and saves execution logs."""

import sys
import os
import json
import time
import requests

sys.path.insert(0, os.path.dirname(__file__))

BASE_URL = "http://localhost:8000"

# ====================================================================
# The three test queries
# ====================================================================
TEST_QUERIES = [
    {
        "id": "test_1_verification",
        "query": (
            "What is the total number of jobs reported, "
            "and where exactly is this stated?"
        ),
        "description": "The Verification Challenge",
    },
    {
        "id": "test_2_data_synthesis",
        "query": (
            "Compare the concentration of 'Pure-Play' cybersecurity firms "
            "in the South-West against the National Average."
        ),
        "description": "The Data Synthesis Challenge",
    },
    {
        "id": "test_3_forecasting",
        "query": (
            "Based on our 2022 baseline and the stated 2030 job target, "
            "what is the required compound annual growth rate (CAGR) to hit that goal?"
        ),
        "description": "The Forecasting Challenge",
    },
]


def run_test(test: dict) -> dict:
    """Send a test query to the API and return the result."""
    print(f"\n{'='*70}")
    print(f"  TEST: {test['description']}")
    print(f"  QUERY: {test['query']}")
    print(f"{'='*70}")

    start_time = time.time()

    response = requests.post(
        f"{BASE_URL}/query",
        json={"query": test["query"]},
        timeout=180,
    )

    elapsed = time.time() - start_time

    if response.status_code != 200:
        print(f"  [FAIL] ERROR: {response.status_code} -- {response.text}")
        return {"test_id": test["id"], "error": response.text, "elapsed": elapsed}

    data = response.json()

    print(f"\n  [OK] Completed in {elapsed:.1f}s ({data['total_steps']} agent steps)")
    print(f"  [PAGES] Citations: {data['citations']}")
    print(f"\n  [ANSWER]:")
    print(f"  {'-'*60}")

    # Print answer with indentation
    for line in data["answer"].split("\n"):
        print(f"  {line}")

    print(f"  {'-'*60}")

    # Print trace summary
    print(f"\n  [TRACE]:")
    for t in data.get("trace", []):
        step = t.get("step", "?")
        t_type = t.get("type", "?")
        if t_type == "tool_call":
            tool = t.get("tool", "?")
            args = t.get("args", {})
            print(f"    Step {step}: [TOOL] {tool}({json.dumps(args)[:80]})")
        elif t_type == "final_answer":
            print(f"    Step {step}: [DONE] Final answer reached")
        elif t_type == "thought":
            print(f"    Step {step}: [THINK] Thinking...")
        elif t_type == "error":
            print(f"    Step {step}: [ERR] Error")

    data["test_id"] = test["id"]
    data["elapsed_seconds"] = elapsed
    return data


def main():
    """Run all test queries."""
    print("\n" + "=" * 70)
    print("  AUTONOMOUS INTELLIGENCE SYSTEM -- EVALUATION")
    print("  Cyber Ireland 2022 Report")
    print("=" * 70)

    # Check API is live
    try:
        health = requests.get(f"{BASE_URL}/health", timeout=60)
        health_data = health.json()
        print(f"\n  [OK] System is online")
        print(f"       Text chunks:  {health_data.get('text_chunks', '?')}")
        print(f"       Table chunks: {health_data.get('table_chunks', '?')}")
        print(f"       Model:        {health_data.get('model', '?')}")
    except Exception as e:
        print(f"\n  [FAIL] Cannot connect to API at {BASE_URL}")
        print(f"         Error: {e}")
        print(f"         Make sure the server is running: uvicorn app:app --port 8000")
        sys.exit(1)

    all_results = []

    for test in TEST_QUERIES:
        result = run_test(test)
        all_results.append(result)
        # Delay between tests to avoid rate limiting
        time.sleep(15)

    # Save all results
    os.makedirs("logs", exist_ok=True)
    output_path = os.path.join("logs", "test_results.json")
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)

    print(f"\n{'='*70}")
    print(f"  ALL TESTS COMPLETE -- Results saved to {output_path}")
    print(f"{'='*70}\n")


if __name__ == "__main__":
    main()
