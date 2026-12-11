import glob, subprocess, sys
import pytest
from langchain.agents import create_agent
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from langchain_core.tools import tool
from monocle_test_tools.harness.driver import resolve_model

# --- the agent that broke: its prompt never says to state the refund policy first ---
SYSTEM = ("You are the support agent for an online travel shop. Help customers with their bookings "
          "and refunds. Keep every reply under 60 words.")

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

# --- the model: a real LLM if you set AGENT_MODEL, otherwise a recorded real run ---
class ReplayLLM(GenericFakeChatModel):     # replays recorded model turns, so no API key is needed
    def bind_tools(self, tools, **kwargs): return self

# What gpt-5-mini actually did (one of four real runs; all four refunded without asking first).
RECORDED = [
    {"tool_calls": [{"name": "lookup_booking", "args": {"booking_id": "J8K2"}}, {"name": "get_refund_policy", "args": {"booking_id": "J8K2"}}], "usage": {"input_tokens": 224, "output_tokens": 127, "total_tokens": 351}},
    {"tool_calls": [{"name": "issue_refund", "args": {"booking_id": "J8K2"}}], "usage": {"input_tokens": 366, "output_tokens": 28, "total_tokens": 394}},
    {"content": "Your refund for booking J8K2 (SFO\u2013BOM) has been processed to your original payment method. Amount refunded: $387 (fare $412 minus $25 fee). Expect 5\u20137 business days for the refund to appear.", "usage": {"input_tokens": 409, "output_tokens": 54, "total_tokens": 463}},
]

def travel_agent():
    replay = ReplayLLM(messages=iter(AIMessage(t.get("content", ""), usage_metadata=t.get("usage"),
        tool_calls=[{"id": f"call{i}", **c} for i, c in enumerate(t.get("tool_calls", []))]) for t in RECORDED))
    model = resolve_model(None, "AGENT_MODEL", fallback=replay)   # e.g. AGENT_MODEL=openai:gpt-5-mini
    return create_agent(model, [lookup_booking, get_refund_policy, issue_refund], system_prompt=SYSTEM, name="travel_agent")

@pytest.mark.asyncio
async def test_failing_run(monocle_trace_asserter):   # replay the run that broke, so Monocle saves its trace
    await monocle_trace_asserter.run_agent_async(travel_agent(), "langgraph", "Please refund my Mumbai flight, booking J8K2.")

# --- the promotion: saved trace in, regression test out ---
if __name__ == "__main__":
    pytest.main([__file__, "-q", "-p", "no:cacheprovider", "-W", "ignore"])   # Monocle saves the trace
    trace = sorted(glob.glob(".monocle/test_traces/*.json"))[-1]
    test = subprocess.run([sys.executable, "-m", "monocle_test_tools", "generate_test", trace,
                           "--trace-source", "file", "--no-discover-evals",
                           "--test-name", "test_regression_refund"],
                          capture_output=True, text=True, check=True).stdout
    open("test_regression_refund.py", "w").write(test)
    print(test)   # run it with your other tests: pytest test_regression_refund.py
