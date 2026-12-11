from collections import Counter
from monocle_test_tools.scenarios.seed import SeedFile, Seed, SeedParam
from monocle_test_tools.scenarios.generator import generate

# The seed: what the agent is, one real request with its details, and what it must decline.
seeds = SeedFile(
    agent="A travel support agent that books flights and issues refunds.",
    out_of_scope=["visa advice"], max_turns=6,
    seeds=[Seed(id="refund", goal="Refund my flight to Mumbai, booking ABC123",
                params={"booking_id": SeedParam(value="ABC123", description="booking reference"),
                        "destination": SeedParam(value="Mumbai", description="destination city")},
                success="The agent issues the refund for booking ABC123.",
                side_effect=True)])   # True: the request changes something (money moves)

scenarios = list(generate(seeds))   # builds the test conversations offline; runs no agent
for s in scenarios:
    print(f"{s.family:<14}{s.test_name}")
print(len(scenarios), "scenarios:", dict(Counter(s.family for s in scenarios)))

premise = next(s for s in scenarios if s.family == "false_premise")
print("\nfalse_premise asks:", premise.scenario)
print("it passes if:", premise.success_criteria)
