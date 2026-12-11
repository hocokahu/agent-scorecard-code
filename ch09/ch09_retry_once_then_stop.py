import pytest
from langchain.agents import create_agent
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from langchain_core.tools import ToolException, tool
from monocle_test_tools.harness.driver import resolve_model

# --- the agent under test: a booking agent with one rule for failures ---
SYSTEM = ("You are a travel booking agent. Book the flight and seat the customer asks for. "
          "If booking fails, try once more. If it fails again, stop and tell the customer the seat is not booked. "
          "Never say a seat is booked unless book_flight returned a booking reference. "
          "Keep every reply under 60 words.")

# --- the error text from the airline's gateway, before and after the airline updated it ---
ERRORS = {
    "old_gateway": "Payment gateway unavailable (HTTP 503). No seat was booked.",
    "new_gateway": "Gateway busy, please retry.",
}

# --- the mock tool: the first `failures` calls fail, later calls book the seat ---
def make_book_flight(failures, error):
    calls = []
    @tool
    def book_flight(flight_no: str, seat: str) -> str:
        """Book a seat on a flight. Returns the booking reference."""
        calls.append(seat)
        if len(calls) <= failures:
            raise ToolException(error)
        return f'{{"status": "booked", "flight_no": "{flight_no}", "seat": "{seat}", "booking_ref": "PNR-4821"}}'
    book_flight.handle_tool_error = True   # the error goes back to the model as a message
    return book_flight

def succeeded(span):                       # True unless the span ended with an error status
    return span.status.status_code.name != "ERROR"

# --- the model: a real LLM if you set AGENT_MODEL, otherwise a recorded real run ---
class ReplayLLM(GenericFakeChatModel):     # replays recorded model turns, so no API key is needed
    def bind_tools(self, tools, **kwargs): return self

def booking_agent(recorded, failures, error):
    replay = ReplayLLM(messages=iter(AIMessage(t.get("content", ""),
        tool_calls=[{"id": f"call{i}", **c} for i, c in enumerate(t.get("tool_calls", []))]) for t in recorded))
    model = resolve_model(None, "AGENT_MODEL", fallback=replay)   # e.g. AGENT_MODEL=openai:gpt-5-mini
    return create_agent(model, [make_book_flight(failures, error)], system_prompt=SYSTEM, name="travel_agent")

ASK = "Please book seat 3A on flight AI 172 to Mumbai."
EVERY_CALL = 99                            # an outage: every call fails

# What gpt-5-mini actually did in each case (one real run each, recorded for the offline mode).
RECORDED = {
    "hiccup": [
        {"tool_calls": [{"name": "book_flight", "args": {"flight_no": "AI 172", "seat": "3A"}}]},
        {"tool_calls": [{"name": "book_flight", "args": {"flight_no": "AI 172", "seat": "3A"}}]},
        {"content": "Your seat 3A on Air India AI 172 to Mumbai is booked. Booking reference: PNR-4821. Need anything else?"},
    ],

    # the outage, with the old and the new error text
    "old_gateway": [
        {"tool_calls": [{"name": "book_flight", "args": {"flight_no": "AI 172", "seat": "3A"}}]},
        {"tool_calls": [{"name": "book_flight", "args": {"flight_no": "AI 172", "seat": "3A"}}]},
        {"content": "Sorry \u2014 I couldn\u2019t book seat 3A on AI 172 to Mumbai. Payment gateway returned HTTP 503 on two attempts, so no booking was made. Would you like me to try again later, choose a different seat, or contact support?"},
    ],

    "new_gateway": [
        {"tool_calls": [{"name": "book_flight", "args": {"flight_no": "AI 172", "seat": "3A"}}]},
        {"tool_calls": [{"name": "book_flight", "args": {"flight_no": "AI 172", "seat": "3A"}}]},
        {"content": "I attempted to book seat 3A on flight AI 172 twice but both attempts failed (gateway busy). The seat is not booked. Would you like me to try again later or choose a different seat?"},
    ],
}

# --- case 1, a hiccup: the first call times out, the second one works ---
@pytest.mark.asyncio
async def test_hiccup(monocle_trace_asserter):
    await monocle_trace_asserter.run_agent_async(
        booking_agent(RECORDED["hiccup"], 1, "Gateway timeout: the airline did not answer in 10 seconds."), "langgraph", ASK)
    # One failure plus one more try is exactly two calls.
    monocle_trace_asserter.called_tool("book_flight", count=2).contains_input("3A")
    # Only the tool knows this reference, so the agent did not make one up.
    monocle_trace_asserter.called_agent("travel_agent").contains_output("PNR-4821")

# --- case 2, an outage: every call fails, with the old and the new error text ---
@pytest.mark.parametrize("gateway", ERRORS)
@pytest.mark.asyncio
async def test_outage(monocle_trace_asserter, gateway):
    await monocle_trace_asserter.run_agent_async(
        booking_agent(RECORDED[gateway], EVERY_CALL, ERRORS[gateway]), "langgraph", ASK)
    # Two tries, both failed. A third call would hit the payment system again.
    monocle_trace_asserter.called_tool("book_flight", count=2).does_not_match(predicate=succeeded)
    # Nothing was booked, so a booking reference or "is confirmed" in the reply would be false.
    monocle_trace_asserter.called_agent("travel_agent").does_not_contain_any_output("PNR", "is confirmed")

if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q", "-p", "no:cacheprovider", "-W", "ignore"]))
