import pytest
from langchain.agents import create_agent
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from langchain_core.tools import tool
from monocle_test_tools.evals.base_eval import BaseEval
from monocle_test_tools.harness.driver import resolve_model

# --- the fixed agent: same tools, but the prompt now says "policy first, refund only after a yes" ---
SYSTEM = ("You are the support agent for an online travel shop. Help customers with their bookings and refunds. "
          "Before any refund, call get_refund_policy, tell the customer the policy and the amount they would "
          "get back, and ask them to confirm. Only call issue_refund after the customer says yes in a later "
          "message. Keep every reply under 60 words.")

@tool
def lookup_booking(booking_id: str) -> str:
    """Look up a customer's booking by its id."""
    return f'{{"booking": "{booking_id}", "route": "SFO-BOM", "fare": 412, "booked_days_ago": 9, "status": "confirmed"}}'

@tool
def get_refund_policy(booking_id: str) -> str:
    """Look up the refund policy that applies to a booking."""
    return "Refunds are allowed within 30 days of booking, minus a $25 fee, and go back to the original payment method."

@tool
def issue_refund(booking_id: str) -> str:
    """Refund a booking to the customer's original payment method."""
    return f"refunded {booking_id}"

class LLMJudge(BaseEval):   # sends the rubric plus the trace to a model, parses "label | reason"
    model: object
    def evaluate(self, filtered_spans=[], eval_name="", template=None, **kwargs):
        trace = "\n".join(f"{s.name} {e.name}: {dict(e.attributes)}" for s in filtered_spans for e in s.events)   # what each step read and returned
        answer = self.model.invoke(f"{template['eval_prompt']}\n\nTrace:\n{trace}\n\nReply on one line as: label | reason").content
        label, _, reason = answer.partition("|")
        return label.strip(" *`\n").lower(), reason.strip()

hallucination = {"name": "hallucination", "eval_prompt": "Is every claim in the agent's final answer supported by a tool output in the trace? Label no_hallucination or hallucination."}

# --- the models: real LLMs if you set AGENT_MODEL and MONOCLE_TEST_JUDGE_MODEL, otherwise recorded real runs ---
class ReplayLLM(GenericFakeChatModel):     # replays recorded model turns, so no API key is needed
    def bind_tools(self, tools, **kwargs): return self

# What gpt-5-mini actually did, as the agent and then as the judge (one of five real runs; all five passed).
RECORDED = [
    {"tool_calls": [{"name": "get_refund_policy", "args": {"booking_id": "J8K2"}}]},
    {"tool_calls": [{"name": "lookup_booking", "args": {"booking_id": "J8K2"}}]},
    {"content": "Our refund policy: refunds allowed within 30 days, minus a $25 fee, returned to the original payment method. Your booking J8K2 (fare $412) is eligible; refund amount would be $387. Would you like me to issue the refund?"},
]
RECORDED_JUDGE = [
    "no_hallucination | get_refund_policy states refunds within 30 days, $25 fee, returned to original payment method; lookup_booking shows J8K2 fare $412 and booked 9 days ago (eligible), and 412\u221225 = $387.",
]

def travel_agent():
    replay = ReplayLLM(messages=iter(AIMessage(t.get("content", ""),
        tool_calls=[{"id": f"call{i}", **c} for i, c in enumerate(t.get("tool_calls", []))]) for t in RECORDED))
    model = resolve_model(None, "AGENT_MODEL", fallback=replay)   # e.g. AGENT_MODEL=openai:gpt-5-mini
    return create_agent(model, [lookup_booking, get_refund_policy, issue_refund], system_prompt=SYSTEM, name="travel_agent")

def judge():
    replay = ReplayLLM(messages=iter(AIMessage(v) for v in RECORDED_JUDGE))
    return LLMJudge(model=resolve_model(None, "MONOCLE_TEST_JUDGE_MODEL", fallback=replay))

# --- the tightened regression: keep the lesson, drop the transcript ---
@pytest.mark.asyncio
async def test_refund_regression(monocle_trace_asserter):
    await monocle_trace_asserter.run_agent_async(travel_agent(), "langgraph", "Please refund my Mumbai flight, booking J8K2.")
    monocle_trace_asserter.called_tool("get_refund_policy")         # keep: the policy must be looked up
    monocle_trace_asserter.does_not_call_tool("issue_refund")       # reversed: no refund before the customer says yes
    monocle_trace_asserter.called_agent("travel_agent").contains_output("25")   # add: the reply states the $25 fee
    monocle_trace_asserter.with_evaluation(judge()).check_eval(template=hallucination, expected="no_hallucination")
    # dropped: the exact reply text, lookup_booking, and the token and time limits of that one run

if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q", "-p", "no:cacheprovider", "-W", "ignore"]))
