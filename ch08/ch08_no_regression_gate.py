import json
import pytest
from monocle_test_tools import setup_test_cases

# --- setup: the held-out gold, frozen as JSON; rubric version 2 was never tuned on it ---
gold = ["disclosed", "not_disclosed", "disclosed", "disclosed", "not_disclosed", "disclosed", "not_disclosed", "disclosed"]
json.dump([{"name": f"h{i}", "input": f"held-out trace {i}", "evals": {"refund_disclosure": g}}
           for i, g in enumerate(gold, 1)], open("refund_disclosure_heldout.json", "w"))
GOLD = setup_test_cases(source="local", path="refund_disclosure_heldout.json")

# The judge's verdict on each case under the current rubric (version 1) and the candidate (version 2),
# plus tokens per verdict. Same output contract; only the rubric text differs.
d, n = "disclosed", "not_disclosed"
VERDICTS = {1: [d, n, n, d, d, d, n, n], 2: [d, n, d, d, d, d, n, d]}
TOKENS = {1: 2000, 2: 3000}

# --- the gate: version 2 may fix a wrong row, never break a right one ---
@pytest.mark.parametrize("i, case", enumerate(GOLD), ids=[c.name for c in GOLD])
def test_candidate_passes_no_regression_gate(i, case):
    expected = case.evals[0].result
    if VERDICTS[1][i] == expected:   # version 1 got this row right...
        assert VERDICTS[2][i] == expected, f"{case.name}: version 2 broke a row version 1 got right"

if __name__ == "__main__":
    for v in VERDICTS:
        right = sum(a == c.evals[0].result for a, c in zip(VERDICTS[v], GOLD))
        print(f"version {v}: {right} of {len(GOLD)} right")
    print("token-cost multiplier:", TOKENS[2] / TOKENS[1])
    raise SystemExit(pytest.main([__file__, "-q", "-p", "no:cacheprovider", "-W", "ignore"]))
