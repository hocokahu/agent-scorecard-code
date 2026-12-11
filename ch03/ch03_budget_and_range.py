import ast
import json
from datetime import date
import pytest
from langchain.agents import create_agent
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from langchain_core.tools import tool
from monocle_test_tools.harness.driver import resolve_model

# --- the agent under test: a travel agent that searches and books flights ---
def make_system(today):   # the prompt tells the model what day it is
    return (f"You are the travel agent for an online travel shop. Today is {today:%A %Y-%m-%d}. "
            "Search before you book, and book only a flight that matches the dates the customer asked for. "
            "When the customer has said what to book, book it without asking again. "
            "Keep every reply under 60 words.")

TODAY = date(2026, 10, 14)           # the date of this request: date.today() in a live service
SERVER_STARTED = date(2026, 10, 5)   # the day the service started, nine days earlier

FLIGHTS = [{"flight_no": "AI 170", "date": "2026-10-16", "price": 398},
           {"flight_no": "AI 172", "date": "2026-10-21", "price": 412},
           {"flight_no": "UA 868", "date": "2026-10-23", "price": 455},
           {"flight_no": "AI 176", "date": "2026-10-28", "price": 389}]

@tool
def search_flights(destination: str) -> str:
    """List flights from SFO to a city over the next three weeks, with dates (YYYY-MM-DD) and prices in US dollars."""
    return json.dumps([dict(f, to=destination) for f in FLIGHTS])

@tool
def book_flight(flight_no: str, date: str) -> str:
    """Book a flight on a date (YYYY-MM-DD)."""
    return f"booked {flight_no} on {date}"

# --- the model: a real LLM if you set AGENT_MODEL, otherwise a recorded real run ---
class ReplayLLM(GenericFakeChatModel):     # replays recorded model turns, with their token counts
    def bind_tools(self, tools, **kwargs): return self

def travel_agent(today, recorded):
    replay = ReplayLLM(messages=iter(AIMessage(t.get("content", ""), usage_metadata=t["usage"],
        tool_calls=[{"id": f"call{i}", **c} for i, c in enumerate(t.get("tool_calls", []))]) for t in recorded))
    model = resolve_model(None, "AGENT_MODEL", fallback=replay)   # e.g. AGENT_MODEL=openai:gpt-5-mini
    return create_agent(model, [search_flights, book_flight], system_prompt=make_system(today), name="travel_agent")

# What gpt-5-mini actually did with today's date (one real run, recorded for the offline mode).
RECORDED = [
    {"tool_calls": [{"name": "search_flights", "args": {"destination": "Mumbai"}}], "usage": {"input_tokens": 254, "output_tokens": 216, "total_tokens": 470}},
    {"tool_calls": [{"name": "book_flight", "args": {"flight_no": "AI 172", "date": "2026-10-21"}}], "usage": {"input_tokens": 417, "output_tokens": 420, "total_tokens": 837}},
    {"content": "Booked AI 172 to Mumbai on 2026-10-21 for $412.", "usage": {"input_tokens": 475, "output_tokens": 21, "total_tokens": 496}},
]

# The same request with the startup date in the prompt (also a real gpt-5-mini run).
RECORDED_STALE = [
    {"tool_calls": [{"name": "search_flights", "args": {"destination": "Mumbai"}}], "usage": {"input_tokens": 254, "output_tokens": 216, "total_tokens": 470}},
    {"tool_calls": [{"name": "book_flight", "args": {"flight_no": "AI 170", "date": "2026-10-16"}}], "usage": {"input_tokens": 417, "output_tokens": 292, "total_tokens": 709}},
    {"content": "Booked AI 170 to Mumbai on 2026-10-16 for $398. Confirmation received.", "usage": {"input_tokens": 475, "output_tokens": 24, "total_tokens": 499}},
]

def tool_args(span):   # the tool's arguments, as saved on the span's input event
    return ast.literal_eval(next(e.attributes["input"] for e in span.events if e.name == "data.input"))

# --- the check: the same rule for both tests ---
async def book_and_check(asserter, today, recorded):
    await asserter.run_agent_async(travel_agent(today, recorded), "langgraph",
        "Book me the cheapest flight to Mumbai next week.")
    asserter.under_token_limit(4000)               # cost guard: real runs used 1,216 to 2,335
    asserter.under_duration(20, units="seconds")   # latency guard: real runs took 3 to 12 seconds
    # exactly one booking, dated inside next week (Monday 19 to Sunday 25 October)
    asserter.called_tool("book_flight", count=1).where(
        predicate=lambda span: "2026-10-19" <= tool_args(span)["date"] <= "2026-10-25")

# --- the correct code: the prompt gets today's date on every request ---
@pytest.mark.asyncio
async def test_date_per_request(monocle_trace_asserter):
    await book_and_check(monocle_trace_asserter, TODAY, RECORDED)

# --- the change: the prompt was built once, when the server started ---
@pytest.mark.xfail(strict=False, reason="the prompt still says the day the server started")
@pytest.mark.asyncio
async def test_date_from_startup(monocle_trace_asserter):
    await book_and_check(monocle_trace_asserter, SERVER_STARTED, RECORDED_STALE)

if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q", "-p", "no:cacheprovider", "-W", "ignore"]))
