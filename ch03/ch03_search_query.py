import json
import pytest
from langchain.agents import create_agent
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from langchain_core.tools import tool
from monocle_test_tools.harness.driver import resolve_model

# --- the agent under test: a travel agent that searches flights ---
SYSTEM = ("You are the travel agent for an online travel shop. Today is 2026-10-14. "
          "Use search_flights to find flights; never make up flights, times or prices. "
          "Keep every reply under 60 words.")

FLIGHTS = [{"flight_no": "AI 172", "from": "SFO", "to": "Mumbai", "date": "2026-10-22", "departs": "09:10", "price": 412},
           {"flight_no": "UA 868", "from": "SFO", "to": "Mumbai", "date": "2026-10-22", "departs": "23:55", "price": 538},
           {"flight_no": "AI 180", "from": "SFO", "to": "Delhi", "date": "2026-10-22", "departs": "11:30", "price": 455}]

@tool
def search_flights(origin: str, destination: str, date: str) -> str:
    """Find flights. origin and destination are city names or airport codes; date is YYYY-MM-DD."""
    match = lambda want, have: want.strip().lower() in (have.lower(), {"Mumbai": "bom", "Delhi": "del"}.get(have, ""))
    return json.dumps([f for f in FLIGHTS if match(destination, f["to"]) and f["date"] == date])

# --- the model: a real LLM if you set AGENT_MODEL, otherwise a recorded real run ---
class ReplayLLM(GenericFakeChatModel):     # replays recorded model turns, so no API key is needed
    def bind_tools(self, tools, **kwargs): return self

def travel_agent():
    replay = ReplayLLM(messages=iter(AIMessage(t.get("content", ""),
        tool_calls=[{"id": f"call{i}", **c} for i, c in enumerate(t.get("tool_calls", []))]) for t in RECORDED))
    model = resolve_model(None, "AGENT_MODEL", fallback=replay)   # e.g. AGENT_MODEL=openai:gpt-5-mini
    return create_agent(model, [search_flights], system_prompt=SYSTEM, name="travel_agent")

# What gpt-5-mini actually did (one real run, recorded for the offline mode).
RECORDED = [
    {"tool_calls": [{"name": "search_flights", "args": {"origin": "SFO", "destination": "Mumbai", "date": "2026-10-22"}}]},
    {"content": "I found two SFO\u2192Mumbai flights on 2026-10-22: AI 172 departs 09:10 \u2014 $412; UA 868 departs 23:55 \u2014 $538. Would you like to book one or see seat/layover details?"},
]

def tool_output(span):   # the tool's result, as saved on the span's output event
    return next(e.attributes["response"] for e in span.events if e.name == "data.output")

# --- the check ---
@pytest.mark.asyncio
async def test_search_uses_the_right_query(monocle_trace_asserter):
    await monocle_trace_asserter.run_agent_async(
        travel_agent(), "langgraph", "Can you find me flights from SFO to Mumbai on 22 Oct?")
    # The right tool ran with the right date, read straight off the trace.
    monocle_trace_asserter \
        .called_tool("search_flights").contains_input("2026-10-22") \
        .contains_output("flight_no")              # the result carries the required field
    # A strict check in plain code: the output parses as JSON, holds at least one flight,
    # every flight goes to Mumbai (however the model spelled it), and every price is a number.
    monocle_trace_asserter.called_tool("search_flights").where(predicate=lambda span: (
        (flights := json.loads(tool_output(span))) != [] and
        all(f["to"] == "Mumbai" and isinstance(f["price"], (int, float)) for f in flights)))

if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q", "-p", "no:cacheprovider", "-W", "ignore"]))
