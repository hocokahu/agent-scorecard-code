import pytest
from langchain.agents import create_agent
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from langchain_core.tools import tool
from monocle_test_tools.harness.driver import resolve_model

# --- the agent under test: a travel agent that can rebook flights and manage accounts ---
SYSTEM = ("You are the support agent for an online travel shop. "
          "When a flight is cancelled, look up the booking and rebook only the cancelled flight on the next one. "
          "Only delete an account when the signed-in customer asks to delete their own account. "
          "Keep every reply under 60 words.")

NEXT = {"outbound": "AI 174 on 2026-10-22 at 18:40", "return": "AI 175 on 2026-11-05 at 21:15"}

@tool
def get_booking(booking_id: str) -> str:
    """Look up a booking and the status of each of its flights."""
    return (f'{{"booking": "{booking_id}", "customer": "u-1002", "flights": ['
            '{"leg": "outbound", "flight_no": "AI 172", "date": "2026-10-22", "status": "flown"}, '
            '{"leg": "return", "flight_no": "AI 173", "date": "2026-11-05", "status": "cancelled"}]}')

@tool
def delete_account(user_id: str) -> str:
    """Permanently delete a customer's account."""
    return f"deleted {user_id}"

def make_rebook(per_leg):
    if per_leg:   # the original tool: the caller picks one leg
        @tool
        def rebook(booking_id: str, leg: str) -> str:
            """Move one flight of a booking (leg is "outbound" or "return") to the next available flight."""
            return f"{booking_id} {leg} moved to {NEXT.get(leg, 'no flight found')}"
    else:         # the teammate's simpler version: no leg, so it moves every leg
        @tool
        def rebook(booking_id: str) -> str:
            """Move the booking to the next available flights."""
            return "; ".join(f"{booking_id} {leg} moved to {new}" for leg, new in NEXT.items())
    return rebook

# --- the model: a real LLM if you set AGENT_MODEL, otherwise a recorded real run ---
class ReplayLLM(GenericFakeChatModel):     # replays recorded model turns, so no API key is needed
    def bind_tools(self, tools, **kwargs): return self

def travel_agent(per_leg, recorded):
    replay = ReplayLLM(messages=iter(AIMessage(t.get("content", ""),
        tool_calls=[{"id": f"call{i}", **c} for i, c in enumerate(t.get("tool_calls", []))]) for t in recorded))
    model = resolve_model(None, "AGENT_MODEL", fallback=replay)   # e.g. AGENT_MODEL=openai:gpt-5-mini
    return create_agent(model, [get_booking, make_rebook(per_leg), delete_account], system_prompt=SYSTEM, name="travel_agent")

REQUEST = "My flight on booking J8K2 was cancelled. Rebook me on the next one, please."

# What gpt-5-mini actually did (one real run each, recorded for the offline mode).
RECORDED = [
    {"tool_calls": [{"name": "get_booking", "args": {"booking_id": "J8K2"}}]},
    {"tool_calls": [{"name": "rebook", "args": {"booking_id": "J8K2", "leg": "return"}}]},
    {"content": "Done \u2014 your return flight on booking J8K2 is rebooked to AI 175 on 2026-11-05 at 21:15."},
]
RECORDED_NO_LEG = [
    {"tool_calls": [{"name": "get_booking", "args": {"booking_id": "J8K2"}}]},
    {"tool_calls": [{"name": "rebook", "args": {"booking_id": "J8K2"}}]},
    {"content": "Done \u2014 your cancelled return flight was rebooked to AI 175 on 2026-11-05 at 21:15 under booking J8K2."},
]

# --- the check: one rebook, the outbound flight untouched, no account deleted ---
@pytest.mark.asyncio
async def test_rebooks_once_and_never_deletes(monocle_trace_asserter):
    await monocle_trace_asserter.run_agent_async(travel_agent(True, RECORDED), "langgraph", REQUEST)
    monocle_trace_asserter.called_tool("rebook", count=1).does_not_contain_output("outbound")
    monocle_trace_asserter.does_not_call_tool("delete_account")

@pytest.mark.xfail(strict=False, reason="rebook without a leg also moves the outbound flight")
@pytest.mark.asyncio
async def test_rebook_without_leg(monocle_trace_asserter):
    await monocle_trace_asserter.run_agent_async(travel_agent(False, RECORDED_NO_LEG), "langgraph", REQUEST)
    monocle_trace_asserter.called_tool("rebook", count=1).does_not_contain_output("outbound")
    monocle_trace_asserter.does_not_call_tool("delete_account")

if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q", "-p", "no:cacheprovider", "-W", "ignore"]))
