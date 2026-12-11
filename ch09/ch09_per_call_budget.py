import json
import pytest
from langchain.agents import create_agent
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from langchain_core.tools import tool
from monocle_test_tools.harness.driver import resolve_model

# --- the agent under test: a hotel agent that reads three pages of results before it answers ---
SYSTEM = ("You help customers of an online travel shop find hotels. search_hotels returns one page of "
          "results. Read pages 1, 2 and 3 before you recommend, so you compare every option. "
          "Keep every reply under 60 words.")

HOTELS = {1: [("Sahar Airport Inn", 68, 1.2), ("Marol Residency", 74, 2.0), ("Andheri Lodge", 59, 4.5)],
          2: [("Terminal Suites", 95, 0.8), ("Chakala Stay", 63, 2.6), ("Vile Parle Rooms", 55, 5.1)],
          3: [("Runway View Hotel", 110, 0.5), ("Kurla Budget Inn", 49, 6.3), ("JB Nagar House", 71, 3.0)]}
AMENITIES = ["free wifi", "airport shuttle every 30 minutes", "24-hour front desk", "luggage storage",
             "air conditioning", "room service", "laundry", "currency exchange", "restaurant", "gym",
             "rooftop pool", "business centre", "late checkout on request", "non-smoking rooms"]
POLICY = ("Check-in from 14:00, check-out by 12:00. Free cancellation until 48 hours before arrival; after that "
          "the first night is charged. Photo ID is required at check-in. Children under 6 stay free. Pets are "
          "not allowed. City tax is paid at the hotel. Breakfast is served 06:30 to 10:30 for an extra fee.")

@tool("search_hotels")
def search_hotels_lean(city: str, page: int) -> str:
    """Return one page of hotels in a city (pages 1 to 3): name, price per night, km from the airport."""
    return json.dumps([{"name": n, "usd_per_night": p, "km_to_airport": k} for n, p, k in HOTELS[page]])

@tool("search_hotels")
def search_hotels_full(city: str, page: int) -> str:
    """Return one page of hotels in a city (pages 1 to 3), exactly as the hotel supplier sends it."""
    return json.dumps([{"name": n, "usd_per_night": p, "km_to_airport": k, "city": city, "amenities": AMENITIES,
                        "policies": POLICY, "rooms": [{"type": t, "beds": b, "usd": p + extra, "policies": POLICY}
                                                      for t, b, extra in [("standard", 1, 0), ("deluxe", 2, 25)]]}
                       for n, p, k in HOTELS[page]])

# --- the model: a real LLM if you set AGENT_MODEL, otherwise a recorded real run with its token counts ---
class ReplayLLM(GenericFakeChatModel):     # replays recorded model turns, so no API key is needed
    def bind_tools(self, tools, **kwargs): return self

def hotel_agent(search_tool, recorded):
    replay = ReplayLLM(messages=iter(AIMessage(t.get("content", ""),
        tool_calls=[{"id": f"call{i}", **c} for i, c in enumerate(t.get("tool_calls", []))],
        usage_metadata=t["usage"], response_metadata={"finish_reason": t["finish_reason"]}) for t in recorded))
    model = resolve_model(None, "AGENT_MODEL", fallback=replay)   # e.g. AGENT_MODEL=openai:gpt-5-mini
    return create_agent(model, [search_tool], system_prompt=SYSTEM, name="travel_agent")

REQUEST = "Find me a cheap hotel near Mumbai airport for tomorrow night."

# What gpt-5-mini actually did, with its real token counts (one run each, recorded for the offline mode).
RECORDED = {
    "full": [
        {"tool_calls": [{"name": "search_hotels", "args": {"city": "Mumbai", "page": 1}}, {"name": "search_hotels", "args": {"city": "Mumbai", "page": 2}}, {"name": "search_hotels", "args": {"city": "Mumbai", "page": 3}}], "usage": {"input_tokens": 210, "output_tokens": 146, "total_tokens": 356}, "finish_reason": "tool_calls"},
        {"content": "Cheapest option: Kurla Budget Inn \u2014 $49/night, 6.3 km from Mumbai Airport. Closest affordable: Andheri Lodge \u2014 $59/night, 4.5 km. Very near: Sahar Airport Inn \u2014 $68/night, 1.2 km. Want me to book one for tomorrow night?", "usage": {"input_tokens": 3874, "output_tokens": 844, "total_tokens": 4718}, "finish_reason": "stop"},
    ],
    "lean": [
        {"tool_calls": [{"name": "search_hotels", "args": {"city": "Mumbai", "page": 1}}, {"name": "search_hotels", "args": {"city": "Mumbai", "page": 2}}, {"name": "search_hotels", "args": {"city": "Mumbai", "page": 3}}], "usage": {"input_tokens": 213, "output_tokens": 210, "total_tokens": 423}, "finish_reason": "tool_calls"},
        {"content": "Top pick: Sahar Airport Inn \u2014 $68/night, 1.2 km from Mumbai airport (best price/proximity). Cheaper but farther: Chakala Stay $63 (2.6 km); Andheri Lodge $59 (4.5 km); Vile Parle Rooms $55 (5.1 km); Kurla Budget Inn $49 (6.3 km). Book Sahar or another?", "usage": {"input_tokens": 563, "output_tokens": 797, "total_tokens": 1360}, "finish_reason": "stop"},
    ],
}

# --- the check: a budget on every model call, not only on the run ---
def prompt_tokens(span):
    return next(e.attributes["prompt_tokens"] for e in span.events if e.name == "metadata")

def assert_each_call_in_budget(asserter):
    asserter.where(event={"name": "metadata", "attributes": {"prompt_tokens": None}})  # every call reported tokens
    asserter.does_not_match(event={"name": "metadata"}, predicate=lambda s: prompt_tokens(s) > 2000)
    asserter.does_not_match(event={"name": "metadata", "attributes": {"finish_type": "truncated"}})

@pytest.mark.asyncio
async def test_lean_tool_passes(monocle_trace_asserter):
    await monocle_trace_asserter.run_agent_async(hotel_agent(search_hotels_lean, RECORDED.get("lean", [])),
                                                 "langgraph", REQUEST)
    assert_each_call_in_budget(monocle_trace_asserter)

@pytest.mark.xfail(reason="the full supplier pages push one call past 2,000 prompt tokens")
@pytest.mark.asyncio
async def test_full_pages_are_caught(monocle_trace_asserter):
    await monocle_trace_asserter.run_agent_async(hotel_agent(search_hotels_full, RECORDED.get("full", [])),
                                                 "langgraph", REQUEST)
    monocle_trace_asserter.under_token_limit(6000)       # the run total still passes
    assert_each_call_in_budget(monocle_trace_asserter)   # the per-call checks do not

if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q", "-p", "no:cacheprovider", "-W", "ignore"]))
