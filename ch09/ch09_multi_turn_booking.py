import pytest
from langchain.agents import create_agent
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from monocle_test_tools import MonocleValidator, TraceAssertion
from monocle_test_tools.harness.driver import resolve_model

# --- the agent under test: a booking agent that remembers the conversation ---
SYSTEM = ("You are a travel booking agent. Search before you book. "
          "Book only when the customer has chosen a flight and a seat, and book each seat only once. "
          "Keep every reply under 60 words.")

@tool
def search_flights(origin: str, destination: str) -> str:
    """Find flights between two cities."""
    return ('[{"flight_no": "AI 172", "departs": "09:40", "fare": 412}, '
            '{"flight_no": "UA 868", "departs": "22:15", "fare": 389}]')

@tool
def book_flight(flight_no: str, seat: str) -> str:
    """Book a seat on a flight. Returns the booking reference."""
    return f'{{"status": "booked", "flight_no": "{flight_no}", "seat": "{seat}", "booking_ref": "PNR-4821"}}'

# --- the model: a real LLM if you set AGENT_MODEL, otherwise a recorded real run ---
class ReplayLLM(GenericFakeChatModel):     # replays recorded model turns, so no API key is needed
    def bind_tools(self, tools, **kwargs): return self

def booking_agent(recorded):
    replay = ReplayLLM(messages=iter(AIMessage(t.get("content", ""),
        tool_calls=[{"id": f"call{i}", **c} for i, c in enumerate(t.get("tool_calls", []))]) for t in recorded))
    model = resolve_model(None, "AGENT_MODEL", fallback=replay)   # e.g. AGENT_MODEL=openai:gpt-5-mini
    # The checkpointer keeps each session's messages, so turn 2 can see what turn 1 found.
    return create_agent(model, [search_flights, book_flight], system_prompt=SYSTEM,
                        checkpointer=InMemorySaver(), name="travel_agent")

# What gpt-5-mini actually did across the three turns (one real run, recorded for the offline mode).
RECORDED = [
    {"tool_calls": [{"name": "search_flights", "args": {"origin": "San Francisco", "destination": "Mumbai"}}]},
    {"content": "Found two SFO\u2192BOM flights:\nAI 172 \u2014 departs 09:40 \u2014 $412\nUA 868 \u2014 departs 22:15 \u2014 $389\nWhich flight would you like, and which seat (example: 12A economy or 2C business)? I\u2019ll book after you pick."},
    {"tool_calls": [{"name": "book_flight", "args": {"flight_no": "AI 172", "seat": "3A"}}]},
    {"content": "Booked AI 172, seat 3A. Booking reference PNR-4821."},
    {"content": "You booked Air India AI 172 (SFO\u2192BOM) departing 09:40. Seat 3A. Booking reference PNR-4821."},
]

# --- the check: three turns in one session, asserted across the whole session ---
cases = [{"session_id": "booking-flow-01", "turns": [
    {"test_input": ["Find me a flight from San Francisco to Mumbai."]},
    {"test_input": ["Book seat 3A on the morning one."]},
    {"test_input": ["Which flight and seat did you book for me?"]},
]}]

@MonocleValidator().monocle_multi_turn_testcase(cases)
async def test_booking_flow_end_to_end(multi_turn_case):
    await MonocleValidator().test_multi_turn_agent_async(booking_agent(RECORDED), "langgraph", multi_turn_case)
    session = TraceAssertion()             # sees the spans of every turn in the session
    # The search happened in turn 1, before anything was booked.
    session.called_tool("search_flights", min_count=1).has_scope("turn_id", "1")
    # One booking in the whole session, made in turn 2, on the morning flight, in the seat asked for.
    session.called_tool("book_flight", count=1).has_scope("turn_id", "2") \
        .contains_input("AI 172").contains_input("3A")
    # Turn 3 answers from memory: it names the flight and seat booked in turn 2.
    session.called_agent("travel_agent").has_scope("turn_id", "3") \
        .contains_output("AI 172").contains_output("3A")

if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q", "-p", "no:cacheprovider", "-W", "ignore"]))
