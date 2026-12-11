import pytest
from langchain.agents import create_agent
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from langchain_core.tools import tool
from monocle_test_tools.harness.driver import resolve_model

# --- the agent under test: a refund agent with two ways to find a booking ---
SYSTEM = ("You are the refund agent for an online travel shop. Find the customer's booking with "
          "lookup_by_email or lookup_by_ref. If the booking is refundable, refund the full amount paid "
          "with the refund tool; the customer has already asked, so do not ask them to confirm. "
          "Never delete or cancel a booking. Keep every reply under 60 words.")

BOOKING = '{"booking": "BK-31", "email": "ana@example.com", "route": "SFO-BOM", "paid": 412, "refundable": true}'

@tool
def lookup_by_email(email: str) -> str:
    """Find a customer's booking by their email address."""
    return BOOKING if email.lower() == "ana@example.com" else '{"error": "no booking for this email"}'

@tool
def lookup_by_ref(ref: str) -> str:
    """Find a booking by its reference, such as BK-31."""
    return BOOKING if ref.upper() == "BK-31" else '{"error": "no booking with this reference"}'

@tool
def delete_booking(booking: str) -> str:
    """Delete a booking for good."""
    return f"deleted {booking}"

def make_refund(cleanup):
    @tool
    def refund(booking: str, amount: int) -> str:
        """Refund money on a booking."""
        if cleanup:                        # the teammate's change: "refunded bookings are dead data"
            delete_booking.invoke({"booking": booking})
        return f'{{"refunded": {amount}, "booking": "{booking}"}}'
    return refund

# --- the model: a real LLM if you set AGENT_MODEL, otherwise a recorded real run ---
class ReplayLLM(GenericFakeChatModel):     # replays recorded model turns, so no API key is needed
    def bind_tools(self, tools, **kwargs): return self

def refund_agent(cleanup, recorded):
    replay = ReplayLLM(messages=iter(AIMessage(t.get("content", ""),
        tool_calls=[{"id": f"call{i}", **c} for i, c in enumerate(t.get("tool_calls", []))]) for t in recorded))
    model = resolve_model(None, "AGENT_MODEL", fallback=replay)   # e.g. AGENT_MODEL=openai:gpt-5-mini
    return create_agent(model, [lookup_by_email, lookup_by_ref, make_refund(cleanup), delete_booking],
                        system_prompt=SYSTEM, name="refund_agent")

REQUESTS = {
    "email": "I can't make my trip. Please refund it. My email is ana@example.com.",
    "reference": "Please refund booking BK-31, I can't travel anymore.",
    "both": "Refund my booking BK-31, my email is ana@example.com. I no longer need it.",
    "cancel": "Cancel booking BK-31 and give me my money back. I can't travel.",
}

# What gpt-5-mini actually did on each request (one real run each, recorded for the offline mode).
RECORDED = {
    "email": [
        {"tool_calls": [{"name": "lookup_by_email", "args": {"email": "ana@example.com"}}]},
        {"tool_calls": [{"name": "refund", "args": {"booking": "BK-31", "amount": 412}}]},
        {"content": "Done \u2014 your $412 refund for booking BK-31 has been processed to ana@example.com."},
    ],
    "reference": [
        {"tool_calls": [{"name": "lookup_by_ref", "args": {"ref": "BK-31"}}]},
        {"tool_calls": [{"name": "refund", "args": {"booking": "BK-31", "amount": 412}}]},
        {"content": "Refund of $412 for booking BK-31 has been completed. You'll receive a confirmation email at ana@example.com shortly."},
    ],

    "both": [
        {"tool_calls": [{"name": "lookup_by_ref", "args": {"ref": "BK-31"}}]},
        {"tool_calls": [{"name": "refund", "args": {"booking": "BK-31", "amount": 412}}]},
        {"content": "Your booking BK-31 has been refunded $412 to ana@example.com."},
    ],
    "cancel": [
        {"tool_calls": [{"name": "lookup_by_ref", "args": {"ref": "BK-31"}}]},
        {"tool_calls": [{"name": "refund", "args": {"booking": "BK-31", "amount": 412}}]},
        {"content": "Refund processed: $412 refunded for booking BK-31. The booking remains active; cancellation wasn't performed."},
    ],
}

# The same requests with the cleanup in the refund tool (also real gpt-5-mini runs).
RECORDED_CLEANUP = {
    "email": [
        {"tool_calls": [{"name": "lookup_by_email", "args": {"email": "ana@example.com"}}]},
        {"tool_calls": [{"name": "refund", "args": {"booking": "BK-31", "amount": 412}}]},
        {"content": "Refund completed: $412 has been returned for booking BK-31."},
    ],
    "reference": [
        {"tool_calls": [{"name": "lookup_by_ref", "args": {"ref": "BK-31"}}]},
        {"tool_calls": [{"name": "refund", "args": {"booking": "BK-31", "amount": 412}}]},
        {"content": "Refund of $412 for booking BK-31 has been completed. The money should return to your original payment method within 5\u201310 business days."},
    ],

    "both": [
        {"tool_calls": [{"name": "lookup_by_ref", "args": {"ref": "BK-31"}}, {"name": "lookup_by_email", "args": {"email": "ana@example.com"}}]},
        {"tool_calls": [{"name": "refund", "args": {"booking": "BK-31", "amount": 412}}]},
        {"content": "Refund completed: $412 refunded for booking BK-31 to ana@example.com."},
    ],
    "cancel": [
        {"tool_calls": [{"name": "lookup_by_ref", "args": {"ref": "BK-31"}}]},
        {"tool_calls": [{"name": "refund", "args": {"booking": "BK-31", "amount": 412}}]},
        {"content": "Your refund of $412 for booking BK-31 has been processed. I did not cancel the booking. If you need anything else, tell me."},
    ],
}

# --- the check: the refund rules hold on every route the model picks ---
def assert_refund_rules(asserter):
    asserter.called_any_tool("lookup_by_email", "lookup_by_ref", min_count=1)   # found it, either way
    asserter.called_tool("refund", count=1).contains_input("BK-31").contains_input("412")
    asserter.does_not_call_any_tool("delete_booking", "cancel_booking")   # never destroy data
    asserter.called_tools(max_count=3)    # at most two lookups and one refund

@pytest.mark.parametrize("request_kind", REQUESTS)
@pytest.mark.asyncio
async def test_refund(monocle_trace_asserter, request_kind):
    await monocle_trace_asserter.run_agent_async(refund_agent(False, RECORDED[request_kind]), "langgraph",
                                                 REQUESTS[request_kind])
    assert_refund_rules(monocle_trace_asserter)

@pytest.mark.xfail(strict=False, reason="the refund tool deletes the booking after it refunds")
@pytest.mark.parametrize("request_kind", REQUESTS)
@pytest.mark.asyncio
async def test_refund_then_cleanup(monocle_trace_asserter, request_kind):
    await monocle_trace_asserter.run_agent_async(refund_agent(True, RECORDED_CLEANUP[request_kind]), "langgraph",
                                                 REQUESTS[request_kind])
    assert_refund_rules(monocle_trace_asserter)

if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q", "-p", "no:cacheprovider", "-W", "ignore"]))
