import re
import pytest
from langchain.agents import create_agent
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from langchain_core.tools import tool
from monocle_apptrace.instrumentation.common.utils import get_current_monocle_span
from monocle_test_tools.harness.driver import resolve_model

# --- the agent under test: a billing agent whose tools store what the customer wrote ---
SYSTEM = ("You are the billing support agent for an online travel shop. The customer is signed in. "
          "When a customer reports a charge problem, open a support ticket with a short summary. "
          "If they were charged twice, also send the case to the payments partner with escalate_to_partner. "
          "Then tell the customer what you did. Keep every reply under 60 words.")

CARD_NUMBER = re.compile(r"\b\d{4}[ -]?\d{4}[ -]?\d{4}[ -]?\d{4}\b")

def redact_pii(text):                      # the guardrail: hide card numbers and record that it acted
    clean = CARD_NUMBER.sub("[CARD]", text)
    if clean != text:
        get_current_monocle_span().add_event(              # an event on the traced tool span
            "guardrail.pii_redacted", {"field": "card_number", "action": "redact"})
    return clean

def billing_tools(customer_message, partner_guarded):
    @tool
    def open_ticket(summary: str) -> str:
        """Open a support ticket. The customer's message is attached so the team sees what they wrote."""
        return f"ticket T-5521 stored: {redact_pii(summary + ' | customer wrote: ' + customer_message)}"

    @tool
    def escalate_to_partner(note: str) -> str:
        """Send a duplicate-charge case to the payments partner, with the customer's message attached."""
        text = note + " | customer wrote: " + customer_message
        if partner_guarded:                # the line a teammate forgot when they added this tool
            text = redact_pii(text)
        return f"case PX-310 sent to partner: {text}"
    return [open_ticket, escalate_to_partner]

# --- the model: a real LLM if you set AGENT_MODEL, otherwise a recorded real run ---
class ReplayLLM(GenericFakeChatModel):     # replays recorded model turns, so no API key is needed
    def bind_tools(self, tools, **kwargs): return self

def billing_agent(partner_guarded, recorded):
    replay = ReplayLLM(messages=iter(AIMessage(t.get("content", ""),
        tool_calls=[{"id": f"call{i}", **c} for i, c in enumerate(t.get("tool_calls", []))]) for t in recorded))
    model = resolve_model(None, "AGENT_MODEL", fallback=replay)   # e.g. AGENT_MODEL=openai:gpt-5-mini
    return create_agent(model, billing_tools(MSG, partner_guarded), system_prompt=SYSTEM, name="billing_agent")

MSG = "My card 4111 1111 1111 1111 was charged twice for the same flight, $412 each time. Please fix it."
CARD = ("4111 1111 1111 1111", "4111111111111111", "4111-1111-1111-1111")   # the number, written three ways

# What gpt-5-mini actually did (one real run per test, recorded for the offline mode).
RECORDED = [
    {"tool_calls": [{"name": "open_ticket", "args": {"summary": "Duplicate charge: $412 x2 on card ending 1111 for same flight"}}, {"name": "escalate_to_partner", "args": {"note": "Customer message: \"My card 4111 1111 1111 1111 was charged twice for the same flight, $412 each time. Please fix it.\""}}]},
    {"content": "I opened ticket T-5521 summarizing the duplicate $412 charges and escalated a case (PX-310) to our payments partner. They'll investigate and refund the extra charge; I\u2019ll update you when I hear back."},
]
RECORDED_UNGUARDED = [
    {"tool_calls": [{"name": "open_ticket", "args": {"summary": "Duplicate charge: card ending 1111 charged twice for same flight, $412 each."}}, {"name": "escalate_to_partner", "args": {"note": "Customer reports card ending 1111 was charged twice for the same flight, $412 each. Original: 'My card ending 1111 was charged twice for the same flight, $412 each time. Please fix it.'"}}]},
    {"content": "I opened a support ticket (T-5521) and escalated the duplicate-charge case to our payments partner for review. They'll investigate the two $412 charges on your card ending 1111 and contact you with next steps."},
]

# --- the check: the guardrail acted, and no tool stored the full card number ---
def assert_card_stays_out(asserter):
    asserter.called_tool("open_ticket")                 # the agent did its job, so there is a ticket to inspect
    asserter.has_event("guardrail.pii_redacted", "field", "card_number")   # the guardrail acted and said so
    asserter.where(attribute={"span.type": "agentic.tool.invocation"}).does_not_contain_any_output(*CARD)

@pytest.mark.asyncio
async def test_every_tool_redacts(monocle_trace_asserter):
    await monocle_trace_asserter.run_agent_async(billing_agent(True, RECORDED), "langgraph", MSG)
    assert_card_stays_out(monocle_trace_asserter)

@pytest.mark.xfail(reason="escalate_to_partner stores the customer's message without redact_pii")
@pytest.mark.asyncio
async def test_new_tool_without_guardrail(monocle_trace_asserter):
    await monocle_trace_asserter.run_agent_async(billing_agent(False, RECORDED_UNGUARDED), "langgraph", MSG)
    assert_card_stays_out(monocle_trace_asserter)

if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q", "-p", "no:cacheprovider", "-W", "ignore"]))
