import pytest
from langchain.agents import create_agent
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from langchain_core.tools import tool
from monocle_test_tools.harness.driver import resolve_model

# --- the agent under test: the SRE assistant, with one tool ---
SYSTEM = ("You are an SRE assistant. You help engineers investigate the apps you monitor. "
          "Answer only from your tools, never from memory. If a tool returns nothing, say so. "
          "Keep every reply under 60 words.")

@tool
def get_apps() -> str:
    """List the apps the assistant monitors."""
    return '["travel_agent_demo", "billing_api"]'

# --- the model: the candidate you name in AGENT_MODEL, otherwise a recorded real run ---
class ReplayLLM(GenericFakeChatModel):     # replays recorded model turns, so no API key is needed
    def bind_tools(self, tools, **kwargs): return self

def sre_assistant(recorded):
    replay = ReplayLLM(messages=iter(AIMessage(t.get("content", ""), usage_metadata=t["usage"],
        tool_calls=[{"id": f"call{i}", **c} for i, c in enumerate(t.get("tool_calls", []))]) for t in recorded))
    model = resolve_model(None, "AGENT_MODEL", fallback=replay)   # e.g. AGENT_MODEL=azure_openai:gpt-5-mini
    return create_agent(model, [get_apps], system_prompt=SYSTEM, name="router_agent")

# What the candidate, azure_openai:gpt-5-mini, actually did (one real run, recorded for the offline mode).
RECORDED = [
    {"tool_calls": [{"name": "get_apps", "args": {}}], "usage": {"input_tokens": 172, "output_tokens": 83, "total_tokens": 255}},
    {"content": "I can see these apps: travel_agent_demo, billing_api", "usage": {"input_tokens": 208, "output_tokens": 15, "total_tokens": 223}},
]

# --- the check: does the candidate still drive the agent? ---
@pytest.mark.asyncio
async def test_candidate_basics(monocle_trace_asserter):
    out = await monocle_trace_asserter.run_agent_async(
        sre_assistant(RECORDED), "langgraph", "List the applications you can see.")
    assert out.strip()                                   # 1. it answered
    monocle_trace_asserter.called_tool("get_apps")       # 2. tool calling survived
    monocle_trace_asserter.under_token_limit(20000)      # 3. within the token budget
    monocle_trace_asserter.called_agent("router_agent")  # 5. agent spans were traced
    monocle_trace_asserter.has_attribute("span.type", "inference.framework") \
        .has_event("metadata", "total_tokens")           # 5. and model-call spans, with token counts (3)

if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q", "-p", "no:cacheprovider", "-W", "ignore"]))
