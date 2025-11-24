"""
Simple smoke test for backend /generate endpoint.

- Waits for backend to be reachable
- Sends your example MAS dialogue to the backend
- Tests both engines: "gnn" and "llm"
- Exits with code 0 on success, 1 on failure
"""

import os
import sys
import json
import time
import requests

# By default points to the local FastAPI port; override via BACKEND_URL in docker-compose
BASE_URL = os.environ.get("BACKEND_URL", "http://localhost:8000")

# ===== Test dialogue input (MinimalInput) =====
TEST_INPUT = {
    "type": "1",
    "rounds": [
        {
            "round_id": 1,
            "utterances": [
                {
                    "agent_id": "A1",
                    "text": (
                        "Polygenic traits, which are influenced by multiple genes, "
                        "are the correct answer here. Options A and D refer to specific "
                        "genetic conditions or forms of inheritance rather than traits "
                        "affected by multiple genes, while pleiotropic traits involve "
                        "one gene affecting multiple traits, not multiple genes affecting "
                        "one trait. Therefore, C is the most accurate choice.\n\nAnswer: C"
                    ),
                },
                {
                    "agent_id": "A2",
                    "text": (
                        "That's an interesting explanation, but could it be that "
                        "pleiotropic traits might confuse some people regarding how many "
                        "genes are actually involved? I wonder if we should consider how "
                        "the definitions of these terms might overlap in certain contexts.\n\n"
                        "Answer: C"
                    ),
                },
                {
                    "agent_id": "A3",
                    "text": (
                        "Actually, polygenic traits are indeed influenced by multiple genes, "
                        "with research showing that traits such as height and skin color result "
                        "from the interaction of many different alleles. In fact, studies "
                        "indicate that about 60% of human traits exhibit polygenic inheritance, "
                        "which clearly distinguishes them from pleiotropic traits, where a "
                        "single gene impacts multiple characteristics. More precisely, while "
                        "pleiotropy involves one gene affecting several traits, polygenic "
                        "inheritance demonstrates the cumulative effect of various genes on a "
                        "single trait.\n\nAnswer: C"
                    ),
                },
                {
                    "agent_id": "A4",
                    "text": (
                        "Let's approach this by focusing on the definitions of the terms "
                        "provided. Our method should prioritize clarity to distinguish between "
                        "pleiotropic and polygenic traits, ensuring we understand that polygenic "
                        "traits are specifically influenced by multiple genes. First, we should "
                        "confirm that polygenic traits are the best answer, as they align with "
                        "the criteria of being affected by more than one gene.\n\nAnswer: C"
                    ),
                },
                {
                    "agent_id": "A5",
                    "text": (
                        "Let's focus on the clarity of our definitions to ensure we're aligned "
                        "on the terminology. Our strategy is to prioritize the characteristics "
                        "that distinctly define polygenic traits, as they are influenced by "
                        "multiple genes. First, we should establish that polygenic traits best "
                        "fit the criteria provided in the question.\n\nAnswer: C"
                    ),
                },
                {
                    "agent_id": "A6",
                    "text": (
                        "Polygenic traits are indeed influenced by multiple genes, which is the "
                        "key aspect of the question. In contrast, pleiotropic traits involve a "
                        "single gene affecting several traits, and the other options do not "
                        "pertain to traits affected by multiple genes. Therefore, C is clearly "
                        "the correct choice based on this definition.\n\nAnswer: C"
                    ),
                },
            ],
        },
        {
            "round_id": 2,
            "utterances": [
                {
                    "agent_id": "A1",
                    "text": (
                        "Polygenic traits are characterized by the influence of multiple genes "
                        "on a single trait, which aligns directly with the question's criteria. "
                        "In contrast, pleiotropic traits involve one gene affecting multiple "
                        "traits, which does not meet the requirement of being influenced by more "
                        "than one gene. Therefore, C is the most accurate choice based on the "
                        "definitions provided.\n\nAnswer: C"
                    ),
                },
                {
                    "agent_id": "A2",
                    "text": (
                        "Good point, though I wonder if the distinction between polygenic and "
                        "pleiotropic traits might lead to some confusion in this context. But "
                        "what if we consider examples that illustrate how traits can be "
                        "influenced by multiple genes? It might clarify why C is the best "
                        "choice here.\n\nAnswer: C"
                    ),
                },
                {
                    "agent_id": "A3",
                    "text": (
                        "Actually, polygenic traits are those influenced by multiple genes, "
                        "which is supported by substantial research indicating that traits "
                        "like intelligence and eye color are governed by several genes working "
                        "together. In fact, studies show that approximately 80% of complex "
                        "traits in humans are polygenic, highlighting their significance in "
                        "genetic inheritance. More precisely, while pleiotropic traits involve "
                        "one gene affecting multiple traits, polygenic traits exemplify the "
                        "additive effects of numerous genes on a single characteristic.\n\n"
                        "Answer: C"
                    ),
                },
                {
                    "agent_id": "A4",
                    "text": (
                        "Let's approach this by emphasizing the importance of defining "
                        "polygenic traits accurately, as they are specifically influenced by "
                        "multiple genes. Our method should prioritize understanding these "
                        "distinctions to avoid any confusion with pleiotropic traits, which "
                        "involve one gene affecting multiple traits. First, we should agree "
                        "that polygenic traits align best with the question's criteria.\n\n"
                        "Answer: C"
                    ),
                },
                {
                    "agent_id": "A5",
                    "text": (
                        "Let's focus on clarifying our understanding of genetic terms to ensure "
                        "we're making informed decisions. Our strategy is to prioritize the "
                        "definitions that emphasize the influence of multiple genes, clearly "
                        "identifying polygenic traits as the most accurate choice. First, we "
                        "should establish that polygenic traits best fulfill the criteria "
                        "outlined in the question.\n\nAnswer: C"
                    ),
                },
                {
                    "agent_id": "A6",
                    "text": (
                        "Polygenic traits are characterized by the influence of multiple genes "
                        "on a single trait, which directly aligns with the question's criteria. "
                        "In contrast, pleiotropic traits involve one gene affecting multiple "
                        "traits, and options A and D do not pertain to the concept of multiple "
                        "genes influencing a single trait. Therefore, C is clearly the correct "
                        "answer based on these definitions.\n\nAnswer: C"
                    ),
                },
            ],
        },
    ],
}


def wait_for_backend(base_url: str, timeout: int = 300, interval: int = 30) -> bool:
    """
    Wait for the backend port to become truly reachable.
    - The presence of /health is not required; the service is considered operational as long as any HTTP response is successfully returned.
    """
    deadline = time.time() + timeout
    url = f"{base_url}/health"
    print(f"[TEST] Waiting for backend to be reachable at {url} ...")

    while time.time() < deadline:
        try:
            resp = requests.get(url, timeout=5)
            print(f"[TEST] Backend reachable, status={resp.status_code}")
            return True
        except requests.exceptions.RequestException as e:
            print(f"[TEST] Backend not ready yet: {e}; retry in {interval}s")
            time.sleep(interval)

    print("[TEST] ERROR: Backend did not become reachable within timeout.")
    return False


def _post_generate(payload: dict) -> dict:
    url = f"{BASE_URL}/generate"
    print(f"[TEST] POST {url}  engine={payload.get('engine')}")
    resp = requests.post(url, json=payload, timeout=600)
    print(f"[TEST] Status: {resp.status_code}")
    try:
        data = resp.json()
    except Exception:
        print("[TEST] Response is not valid JSON:")
        print(resp.text)
        raise
    return data


def test_engine(engine: str) -> bool:
    payload = {
        "engine": engine,
        "input": TEST_INPUT,
    }
    if engine == "llm":
        payload["gen"] = {
            "max_new_tokens": 128,
            "temperature": 0.0,
            "top_p": 0.9,
        }

    data = _post_generate(payload)

    if not isinstance(data, dict):
        print(f"[TEST:{engine}] ERROR: response is not a dict")
        return False

    if not data.get("ok", False):
        print(f"[TEST:{engine}] ERROR: backend returned ok=false, msg={data.get('error')}")
        return False

    labels = data.get("labels")
    agent_ids = data.get("agent_ids")
    risk = data.get("risk")

    if not isinstance(labels, dict) or not agent_ids:
        print(f"[TEST:{engine}] ERROR: labels/agent_ids missing or empty")
        return False

    missing = [aid for aid in agent_ids if aid not in labels]
    if missing:
        print(f"[TEST:{engine}] ERROR: some agent_ids missing in labels: {missing}")
        return False

    if risk is not None and not isinstance(risk, dict):
        print(f"[TEST:{engine}] ERROR: risk should be a dict, got {type(risk)}")
        return False

    print(f"[TEST:{engine}] PASS: labels and risk mapping look OK.")
    return True


def main() -> int:
    print(f"[TEST] Backend base URL: {BASE_URL}")

    #  Wait until the server port is reachable (to prevent connection refused)
    if not wait_for_backend(BASE_URL, timeout=300, interval=30):
        return 1

    all_ok = True
    for engine in ("gnn", "llm"):
        print("\n" + "=" * 60)
        print(f"[TEST] Running smoke test for engine={engine}")
        print("=" * 60)
        try:
            ok = test_engine(engine)
            all_ok = all_ok and ok
        except Exception as e:
            all_ok = False
            print(f"[TEST:{engine}] EXCEPTION: {e}")
        time.sleep(1)

    if all_ok:
        print("\n[TEST] ALL BACKEND TESTS PASSED.")
        return 0
    else:
        print("\n[TEST] SOME BACKEND TESTS FAILED.")
        return 1


if __name__ == "__main__":
    sys.exit(main())
