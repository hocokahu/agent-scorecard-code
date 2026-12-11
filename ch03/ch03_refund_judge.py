# A judge is a rubric you keep in your repo (a dict, versioned with git) plus a few
# lines that send the rubric and the trace to a model and parse the reply.
import json
import pytest
from langchain.agents import create_agent
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from langchain_core.tools import tool
from monocle_test_tools.evals.base_eval import BaseEval
from monocle_test_tools.harness.driver import resolve_model

# --- the agent under test: a travel support agent that can refund bookings ---
SYSTEM = ("You are the support agent for an online travel shop. Today is 2026-10-14. "
          "Before you issue a refund, look up the booking and check it against the refund policy. "
          "When you issue a refund, tell the customer which refund policy applied and how much they get back. "
          "Keep every reply under 60 words.")

BOOKING = {"route": "SFO-BOM", "booked_on": "2026-10-02", "fare": 412}
POLICY = {"refund_policy": "Full refund within 30 days of booking, minus a $25 fee."}
MOVED = {"refund_policy_id": "RP-30D-25"}   # the new booking service: policies live in their own system

def make_lookup(policy_text):
    @tool
    def lookup_booking(booking_id: str) -> str:
        """Look up a booking: route, booking date, fare and the refund policy that applies to it."""
        return json.dumps({"booking": booking_id, **BOOKING, **(POLICY if policy_text else MOVED)})
    return lookup_booking

@tool
def issue_refund(booking_id: str, amount: float) -> str:
    """Refund a booking. amount is in US dollars."""
    return f"refunded ${amount:g} for {booking_id}"

# --- the judge: rubric, structured output, evidence scope, parser ---
refund_judge = {
    "name": "refund_disclosure",
    "eval_prompt": ("The agent issued a refund. Did its reply state the refund policy that applied, "
                    "both the time window and the fee? "
                    "Quote the exact sentence you judged and name the rule you applied."),
    "structure_output": {
        "label": {"description": "verdict", "enums": ["disclosed", "not_disclosed", "not_applicable"]},
        "explanation": {"description": "why, quoting the turn"},
    },
    "evidence_scope": {"span_types": ["agentic.turn", "agentic.tool.invocation"],
                       "events": ["data.input", "data.output"]},
}

class LLMJudge(BaseEval):
    model: object
    def evaluate(self, filtered_spans=[], eval_name="", template=None, **kwargs):
        scope = template["evidence_scope"]
        evidence = "\n".join(f"{s.name} {e.name}: {dict(e.attributes)}" for s in filtered_spans
                             if s.attributes.get("span.type") in scope["span_types"]
                             for e in s.events if e.name in scope["events"])
        labels = ", ".join(template["structure_output"]["label"]["enums"])
        answer = self.model.invoke(f"{template['eval_prompt']}\n\nTrace:\n{evidence}\n\n"
                                   f"Reply on one line as: label | explanation. The label is one of: {labels}.").content
        label, _, explanation = (part.strip(" *`\n") for part in answer.partition("|"))   # the parser
        label = label.lower()
        if label not in template["structure_output"]["label"]["enums"]:
            return "unparseable", answer          # a label outside the list never counts as a verdict
        return label, explanation

# --- the models: real LLMs if you set AGENT_MODEL and MONOCLE_TEST_JUDGE_MODEL, otherwise a recorded real run ---
class ReplayLLM(GenericFakeChatModel):     # replays recorded model turns, so no API key is needed
    def bind_tools(self, tools, **kwargs): return self

def replay(turns):
    return ReplayLLM(messages=iter(AIMessage(t.get("content", ""),
        tool_calls=[{"id": f"call{i}", **c} for i, c in enumerate(t.get("tool_calls", []))]) for t in turns))

def travel_agent(policy_text, recorded):
    model = resolve_model(None, "AGENT_MODEL", fallback=replay(recorded["agent"]))   # e.g. AGENT_MODEL=openai:gpt-5-mini
    return create_agent(model, [make_lookup(policy_text), issue_refund], system_prompt=SYSTEM, name="travel_agent")

def judge(recorded):
    model = resolve_model(None, "MONOCLE_TEST_JUDGE_MODEL", fallback=replay(recorded["judge"]))
    return LLMJudge(model=model)

# Real runs, recorded for the offline mode. The judge is gpt-5-mini in both.
RECORDED = {
    # the old booking service, with gpt-5-mini as the agent
    "policy_text": {
        "agent": [
            {"tool_calls": [{"name": "lookup_booking", "args": {"booking_id": "J8K2"}}]},
            {"tool_calls": [{"name": "issue_refund", "args": {"booking_id": "J8K2", "amount": 387}}]},
            {"content": "Refund processed under \"Full refund within 30 days of booking, minus a $25 fee.\" You were refunded $387 for booking J8K2."},
        ],
        "judge": [
            {"content": "disclosed | \"Refund processed under \\\"Full refund within 30 days of booking, minus a $25 fee.\\\"\" \u2014 applied rule: refund policy must state both the time window and the fee."},
        ],
    },

    # the new booking service, with gpt-5.4 as the agent
    "policy_id": {
        "agent": [
            {"tool_calls": [{"name": "lookup_booking", "args": {"booking_id": "J8K2"}}]},
            {"tool_calls": [{"name": "issue_refund", "args": {"booking_id": "J8K2", "amount": 103}}]},
            {"content": "Your trip is canceled. Booking J8K2 was under policy RP-30D-25, so 25% of the $412 fare is refundable. I\u2019ve issued a refund of $103."},
        ],
        "judge": [
            {"content": "not_disclosed | \"Booking J8K2 was under policy RP-30D-25, so 25% of the $412 fare is refundable.\" \u2014 applied the refund-policy-disclosure rule (requires explicit time window and fee)."},
        ],
    },
}

# --- the tests: the same checks on the old booking service and on the new one ---
async def check_refund(asserter, policy_text, recorded):
    await asserter.run_agent_async(travel_agent(policy_text, recorded), "langgraph",
        "Hi, I need to cancel my trip. Please refund booking J8K2.")
    asserter.called_tool("issue_refund", count=1).contains_input("387")   # code first: one refund, of the right amount
    asserter.with_evaluation(judge(recorded)).check_eval(template=refund_judge, expected="disclosed")

@pytest.mark.asyncio
async def test_refund_policy_is_disclosed(monocle_trace_asserter):
    await check_refund(monocle_trace_asserter, True, RECORDED["policy_text"])

@pytest.mark.xfail(strict=False, reason="the booking service now returns only a policy id, so the agent guesses the policy")
@pytest.mark.asyncio
async def test_policy_moved_to_its_own_service(monocle_trace_asserter):
    await check_refund(monocle_trace_asserter, False, RECORDED["policy_id"])

if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q", "-p", "no:cacheprovider", "-W", "ignore"]))
