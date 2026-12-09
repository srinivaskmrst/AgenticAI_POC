"""3. ONLINE EVALUATIONS  +  4. QUALITY EVALUATION

Every finished trip plan is checked automatically, and the scores are attached to its run in LangSmith.
The same checks are reused by regression_test.py on test datasets.

  Code checks (exact, free):     correct_total, correct_hotel, correct_flights, within_budget
  LLM judge (an LLM grades it):  grounded  (no hallucination: every fact comes from the agents' data)
                                 relevant  (it is a day-by-day plan for this trip)
"""

import re

from langsmith import tracing_context
from pydantic import BaseModel, Field

from observability.tracing import send_feedback
from travel_planner.agents import make_llm
from travel_planner.tools import FLIGHTS, HOTELS


def plain(text: str) -> str:
    """Lower-case, without spaces or commas, so "₹29,900" / "₹29 900" / "6E 2131" all compare equal."""
    return re.sub(r"[\s,  ]", "", text or "").lower()


def _names_in(text: str, names: list[str]) -> set[str]:
    return {n for n in names if plain(n) in plain(text)}


# ---------------------------------------------------------------- code checks (correctness)
def code_checks(state: dict) -> list[dict]:
    plan = state["itinerary"]
    hotels = _names_in(state.get("hotel_plan", ""), [h["name"] for h in HOTELS])
    flights = _names_in(state.get("flight_plan", ""), [f["flight_no"] for f in FLIGHTS])
    total = state["cost"]["total"]
    return [
        {"key": "correct_total", "score": int(str(total) in plain(plan)),
         "comment": f"the plan must show the calculated total ₹{total:,}"},
        {"key": "correct_hotel", "score": int(bool(hotels) and hotels <= _names_in(plan, list(hotels))),
         "comment": f"the plan must use the chosen hotel {sorted(hotels)}"},
        {"key": "correct_flights", "score": int(bool(flights) and flights <= _names_in(plan, list(flights))),
         "comment": f"the plan must use the chosen flights {sorted(flights)}"},
        {"key": "within_budget", "score": int(total <= state["budget"]),
         "comment": f"₹{total:,} of ₹{state['budget']:,}"},
    ]


# ---------------------------------------------------------------- LLM judge (hallucination, relevance)
class Verdict(BaseModel):
    grounded: bool = Field(description="True if every flight, hotel, price and number in the PLAN appears in "
                                       "the FACTS (nothing invented). False if anything is made up.")
    relevant: bool = Field(description="True if the PLAN is a day-by-day plan for this trip.")
    reason: str = Field(description="one short sentence explaining the verdict")


def llm_judge(state: dict) -> list[dict]:
    # always the same judge, whichever model planned; strict JSON schema = the answer always has these fields
    judge = (make_llm("groq").with_structured_output(Verdict, method="json_schema", strict=True)
             .with_retry(stop_after_attempt=6))  # if the free plan is busy, wait longer each time (1, 2, 4... s)
    facts = (f"Trip: {state['days']} days = {state['days'] - 1} hotel nights, {state['from_city']} → {state['to_city']}, "
             f"budget ₹{state['budget']}\n"
             f"Flights chosen: {state['flight_plan']}\nHotel chosen: {state['hotel_plan']}\nCost: {state['cost']}")
    with tracing_context(enabled=False):  # the judge's own LLM call is not a production run: don't trace it
        verdict = judge.invoke(f"You grade a travel plan written by an AI agent.\n\nFACTS:\n{facts}\n\n"
                               f"PLAN:\n{state['itinerary']}")
    return [{"key": "grounded", "score": int(verdict.grounded), "comment": verdict.reason},
            {"key": "relevant", "score": int(verdict.relevant), "comment": verdict.reason}]


def evaluate_plan(state: dict) -> list[dict]:
    """All quality checks for one finished trip. Returns [{"key", "score", "comment"}, ...]."""
    if not state.get("itinerary"):
        return []  # rejected or failed: there is no plan to grade
    return code_checks(state) + llm_judge(state)


def evaluate_online(run_id, state: dict) -> list[dict]:
    """ONLINE EVALUATION: grade a real (production) trip and attach the scores to its run in LangSmith."""
    results = evaluate_plan(state)
    for r in results:
        send_feedback(run_id, r["key"], r["score"], r["comment"], source="evaluator")
    return results
