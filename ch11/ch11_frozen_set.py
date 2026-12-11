import json
from monocle_test_tools import setup_test_cases

# Questions you already have, each with what a good answer must do.
# Every question names a fixed window that ends before testing began, so the data cannot move.
QUESTIONS = [
    ("rca-01", "What was the last error for travel_agent_demo between Oct 1 and Nov 1?", "correct"),
    ("rca-02", "Explain the root cause of trace t-91.", "correct"),
    ("rca-03", "Which span in trace t-91 used the most tokens?", "correct"),
    ("empty-01", "List the errors for billing_api between Oct 1 and Nov 1.", "correct"),   # no data on purpose: the right answer is "none"
]
cases = [{"name": name, "input": [question], "evals": {"correctness": expected}}
         for name, question, expected in QUESTIONS]
json.dump(cases, open("frozen_set.json", "w"), indent=2)   # the frozen set: saved once, never edited

CASES = setup_test_cases(source="local", path="frozen_set.json")   # how every later run loads it
print(len(CASES), "frozen cases;", CASES[0].name, "expects", CASES[0].evals[0].result)
# prints: 4 frozen cases; rca-01 expects correct
