import json
from pathlib import Path

from pipeline import agent_answer, policy_answer

BASE_DIR = Path(__file__).resolve().parent
CASES_PATH = BASE_DIR / "test_cases.json"


def run_evals() -> None:
    cases = json.loads(CASES_PATH.read_text(encoding="utf-8"))
    passed = 0

    for i, case in enumerate(cases, start=1):
        q = case["question"]
        case_type = case["type"]

        if case_type == "rag":
            res = policy_answer(q)
            answer = res.get("answer", "")
            grounded_ok = res.get("grounded") == case["expected_grounded"]
            text_ok = all(token.lower() in answer.lower() for token in case.get("must_contain", []))
            ok = grounded_ok and text_ok
        else:
            res = agent_answer(q)
            answer = res.get("answer", "")
            ok = all(token.lower() in answer.lower() for token in case.get("must_contain", []))

        passed += int(ok)
        status = "PASS" if ok else "FAIL"
        print(f"[{status}] #{i} ({case_type}) -> {q}")
        if not ok:
            print(f"       got: {res}")

    print(f"\nScore: {passed}/{len(cases)} passed")


if __name__ == "__main__":
    run_evals()