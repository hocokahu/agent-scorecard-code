import json, os
from monocle_test_tools import setup_test_cases

# One week of real requests from saved traces (synthetic here). For each request you
# wrote down the tools a correct run calls and the label the refund_disclosure judge must give.
traffic = [
    {"input": "Refund my Mumbai flight",          "tools": ["state_refund_policy"], "label": "disclosed"},
    {"input": "refund my mumbai flight",          "tools": ["state_refund_policy"], "label": "disclosed"},       # same request, typed in lower case
    {"input": "Find flights to Mumbai on 22 Oct", "tools": ["search_flights"],      "label": "not_applicable"},
    {"input": "find flights to mumbai on 22 oct", "tools": ["search_flights"],      "label": "not_applicable"},  # same request, typed in lower case
    {"input": "Cancel order 4411 and refund it",  "tools": ["cancel_order", "state_refund_policy"], "label": "disclosed"},
]

# Remove duplicates: two requests are the same if their text matches after lower-casing.
seen, unique = set(), []
for t in traffic:
    key = t["input"].lower()
    if key not in seen:
        seen.add(key)
        unique.append(t)
print(f"{len(traffic)} requests -> {len(unique)} unique cases")   # prints: 5 requests -> 3 unique cases

# Freeze the set: each case says "for this input, call these tools and get this judge label".
os.makedirs("cases", exist_ok=True)
json.dump([{"name": f"mined_{i:02}", "input": t["input"], "tools": {n: {} for n in t["tools"]},
            "evals": {"refund_disclosure": t["label"]}} for i, t in enumerate(unique, 1)],
          open("cases/mined_v1.json", "w"), indent=2)

CASES = setup_test_cases(source="local", path="cases/mined_v1.json")   # reload the frozen set
for c in CASES:
    print(c.name, "|", c.input[0], "| must get", c.evals[0].name, "=", c.evals[0].result)
