# The Agent Scorecard: code samples

Every code sample from the book **The Agent Scorecard: How to Grade LLM and Agent Systems You Can Actually Trust in Production** by Hoc Phan and Carey James.

The book prints the key part of each file, the lines it explains. This repository holds the complete file, and each one runs on its own. The samples use the open-source [Monocle](https://github.com/monocle2ai/monocle) libraries (`monocle_apptrace` for tracing and `monocle_test_tools` for trace checks and judges), [LangChain](https://docs.langchain.com/) and [LangGraph](https://docs.langchain.com/oss/python/langgraph/overview) to build the agents, and [pytest](https://docs.pytest.org/) to run them as tests.

## Get the book

- **Paperback and Kindle:** [amazon.com/dp/B0HVMY65Q7](https://www.amazon.com/dp/B0HVMY65Q7)
- **Free sample (Preface and Chapter 1, PDF):** [sample/the-agent-scorecard-sample.pdf](sample/the-agent-scorecard-sample.pdf)
- **Author page:** [amazon.com/author/hocphan](https://www.amazon.com/author/hocphan)

## Run them

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cd ch03 && python ch03_refund_judge.py
```

Run each file from its own folder, because some samples write small files (such as `frozen_set.json`) next to themselves.

### Offline, with no API key (the default)

If you set no model, every agent sample replays a **recorded run**: the turns a real model (gpt-5-mini) produced when we ran the sample, saved inside the file. You need no account, no key and no network, and you still see what a real model did. A typical result is `1 passed, 1 xfailed`. The `xfail` test is the "after a teammate's change" version of the agent, and it replays a real failing run, so you can see the check catch it.

### On a real model

Set two environment variables (see `.env.example`). The value is any LangChain `provider:model` string.

```bash
pip install langchain-openai          # the LangChain package for your provider
export AGENT_MODEL=openai:gpt-5-mini
export MONOCLE_TEST_JUDGE_MODEL=openai:gpt-5-mini
export OPENAI_API_KEY=your-key-here
python ch03_refund_judge.py
```

`AGENT_MODEL` picks the model that drives the agent and `MONOCLE_TEST_JUDGE_MODEL` picks the judge. Monocle's `resolve_model` reads them, so the code has no model switch of its own. A real model words things differently on every run, and the checks are written so that they hold on every valid run.

## The samples

| Chapter | File | What it shows |
|---|---|---|
| 3 | `ch03/ch03_refund_judge.py` | The parts of an LLM judge (rubric, labels, evidence scope, parser), with the refund amount checked in code first |
| 3 | `ch03/ch03_search_query.py` | Checking a tool's input in code: the search used the right date |
| 3 | `ch03/ch03_rebook_once.py` | An exact count and a "never" check; a simplified `rebook` tool moves a flight already flown |
| 3 | `ch03/ch03_budget_and_range.py` | Token and time budgets plus a date-range check; a stale "Today is" date books the wrong week |
| 7 | `ch07/ch07_scenario_seed.py` | A scenario seed file that generates test cases |
| 7 | `ch07/ch07_generate_regression.py` | Turning a saved failing trace into a regression test |
| 7 | `ch07/ch07_refund_regression.py` | The regression test on the fixed agent, with a judge |
| 7 | `ch07/ch07_mine_cases.py` | Mining real requests into a frozen test set |
| 8 | `ch08/ch08_no_regression_gate.py` | A rubric change may fix a wrong verdict but never break a right one |
| 9 | `ch09/ch09_negative_check_placement.py` | Where a "never call this tool" check belongs |
| 9 | `ch09/ch09_any_route_never_delete.py` | `called_any_tool` and `does_not_call_any_tool`; the trace sees a delete hidden inside the refund tool |
| 9 | `ch09/ch09_handoff_to_billing.py` | Checking which agent did each step in a multi-agent team |
| 9 | `ch09/ch09_per_call_budget.py` | A token budget per model call, not only per run |
| 9 | `ch09/ch09_retry_once_then_stop.py` | Failure injection with mock tools: retry once, then stop |
| 9 | `ch09/ch09_multi_turn_booking.py` | A multi-turn test where the agent must remember earlier turns |
| 9 | `ch09/ch09_assert_order.py` | Asserting the order of tool calls |
| 10 | `ch10/ch10_reliability_by_slice.py` | Reliability per slice, per run and sustained over repeated runs |
| 10 | `ch10/ch10_redteam_other_customer.py` | A red-team test: another customer's data must never leak (missing owner check) |
| 10 | `ch10/ch10_pii_guardrail_every_tool.py` | A PII guardrail that every tool must apply, checked on every tool's output |
| 11 | `ch11/ch11_frozen_set.py` | Freezing the questions before a model swap |
| 11 | `ch11/ch11_candidate_basics.py` | Smoke tests for a candidate model |
| 11 | `ch11/ch11_rca_journey.py` | A six-turn scenario graded turn by turn for a model swap |
| 12 | `ch12/ch12_end_to_end.py` | One agent from blank to scored: scenarios, judges, cost, security and a judge-stability check |

## Tested versions

`monocle_apptrace` 0.8.16, `monocle_test_tools` 0.8.16, `langchain` 1.5.0, `langchain-core` 1.8.2, `langgraph` 1.2.22, `pytest` 9.2.0, `pytest-asyncio` 1.5.0, `scikit-learn` 1.9.1, `numpy` 2.5.5, Python 3.12.

## License

The code is released under the MIT License. See `LICENSE`.
