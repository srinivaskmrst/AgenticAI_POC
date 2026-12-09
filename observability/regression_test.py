"""7. DATASET AND REGRESSION TESTING

Run:  python -m observability.regression_test          (test with Groq)
      python -m observability.regression_test gemini   (test with Google Gemini)

1. DATASET: keeps the LangSmith dataset "travel-planner-regression" up to date with
     - fixed test trips, and
     - PRODUCTION FAILURES: real trips that crashed, got a thumbs down, or scored badly on quality.
   Every example gets the expected answer, worked out by code from the sample data.
2. EXPERIMENT: runs the current version of the agents on every example (auto-approving the plan),
   grades each result, and saves it as an experiment. In LangSmith → Datasets → travel-planner-regression
   you can compare experiments side by side (e.g. version 1.0 vs 1.1, or Groq vs Gemini).
"""

import asyncio
import io
import sys
import uuid
from contextlib import redirect_stdout

from langgraph.types import Command
from langsmith import Client

from observability.evaluators import evaluate_plan, plain
from observability.tracing import APP_VERSION, PROJECT
from travel_planner.graph import build_graph
from travel_planner.tools import FLIGHTS, HOTELS, calculate_trip_cost

DATASET = "travel-planner-regression"
TRIP_KEYS = ("from_city", "to_city", "days", "budget")
TEST_TRIPS = [
    {"from_city": "Bengaluru", "to_city": "Delhi", "days": 3, "budget": 35000},   # loop once, then CP Business Inn
    {"from_city": "Bengaluru", "to_city": "Delhi", "days": 3, "budget": 50000},   # big budget: The Connaught Grand
    {"from_city": "Bengaluru", "to_city": "Delhi", "days": 4, "budget": 35000},   # longer trip: Karol Bagh Residency
    {"from_city": "Bengaluru", "to_city": "Delhi", "days": 2, "budget": 20000},   # small budget: Karol Bagh Residency
]

client = Client()


# ---------------------------------------------------------------- expected answers (worked out by code)
def expected_answer(trip: dict) -> dict:
    """Cheapest flights each way + the best-rated hotel that keeps the trip within budget."""
    def cheapest(a, b):
        return min((f for f in FLIGHTS if f["from"] == a and f["to"] == b), key=lambda f: f["price"])
    flight_total = cheapest(trip["from_city"], trip["to_city"])["price"] + cheapest(trip["to_city"], trip["from_city"])["price"]
    for hotel in sorted((h for h in HOTELS if h["city"] == trip["to_city"]), key=lambda h: -h["rating"]):
        cost = calculate_trip_cost.invoke({"flight_total": flight_total, "hotel_price_per_night": hotel["price_per_night"],
                                           "days": trip["days"]})
        if cost["total"] <= trip["budget"]:
            return {"hotel": hotel["name"], "total": cost["total"]}
    return {"hotel": None, "total": None}  # no hotel fits (or the city has no hotels)


# ---------------------------------------------------------------- production failures → test cases
async def _query(project_id: str, **filters) -> list:
    runs = []
    async for run in client.runs.query(project_ids=[project_id], is_root=True, page_size=50,
                                       selects=["id", "inputs", "extra", "error"], **filters):
        runs.append(run)
    return runs


def production_failures() -> list[tuple[dict, str]]:
    """Real trips that went wrong: (trip, why)."""
    project_id = str(client.read_project(project_name=PROJECT).id)
    searches = {
        "crashed": {"has_error": True},
        "thumbs down": {"filter": 'and(eq(feedback_key, "user_feedback"), eq(feedback_score, 0))'},
        "hallucinated": {"filter": 'and(eq(feedback_key, "grounded"), eq(feedback_score, 0))'},
        "wrong total": {"filter": 'and(eq(feedback_key, "correct_total"), eq(feedback_score, 0))'},
    }
    failures = []
    for why, filters in searches.items():
        for run in asyncio.run(_query(project_id, **filters)):
            # the trip is in the run's inputs (first run) or in its metadata (run after the human answered)
            trip = ((run.extra or {}).get("metadata") or {}).get("trip") or run.inputs or {}
            if all(k in trip for k in TRIP_KEYS):
                failures.append(({k: trip[k] for k in TRIP_KEYS}, f"{why}: {(run.error or '')[:150]}".strip(": ")))
    return failures


def update_dataset() -> None:
    if not client.has_dataset(dataset_name=DATASET):
        client.create_dataset(DATASET, description="Travel planner test trips + production failures")
    existing = {tuple(e.inputs[k] for k in TRIP_KEYS) for e in client.list_examples(dataset_name=DATASET)}

    candidates = [(t, "fixed test case") for t in TEST_TRIPS] + production_failures()
    new = []
    for trip, why in candidates:
        if tuple(trip[k] for k in TRIP_KEYS) not in existing:
            existing.add(tuple(trip[k] for k in TRIP_KEYS))
            new.append({"inputs": trip, "outputs": expected_answer(trip), "metadata": {"source": why}})
    if new:
        client.create_examples(dataset_name=DATASET, examples=new)
    failures = sum(1 for _, why in candidates if why != "fixed test case")
    print(f"📚 Dataset '{DATASET}': {len(existing)} examples ({len(new)} new; "
          f"{failures} production failures found, new ones added as test cases)")


# ---------------------------------------------------------------- the experiment
def plan_trip(inputs: dict) -> dict:
    """The app under test: run the whole graph for one trip and approve the plan automatically."""
    team = build_graph()
    config = {"configurable": {"thread_id": str(uuid.uuid4())}}
    with redirect_stdout(io.StringIO()):                        # keep the test output short
        team.invoke({**inputs, "model": model}, config)
        if team.get_state(config).next:                         # paused at human_approval
            team.invoke(Command(resume={"approved": True}), config)
    return team.get_state(config).values


def correct_decision(outputs: dict, reference_outputs: dict) -> dict:
    """Did the agents choose the expected hotel and reach the expected total?"""
    hotel, total = reference_outputs["hotel"], reference_outputs["total"]
    hotel_plan = outputs.get("hotel_plan", "")
    hotel_ok = plain(hotel) in plain(hotel_plan) if hotel else not any(
        plain(h["name"]) in plain(hotel_plan) for h in HOTELS)
    return {"results": [{"key": "expected_hotel", "score": int(hotel_ok), "comment": f"expected {hotel}"},
                        {"key": "expected_total", "score": int(outputs.get("cost", {}).get("total") == total),
                         "comment": f"expected {total}"}]}


def plan_quality(outputs: dict) -> dict:
    """The same quality checks as the online evaluation."""
    return {"results": evaluate_plan(outputs) if outputs.get("itinerary") else [{"key": "has_itinerary", "score": 0}]}


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    model = sys.argv[1] if len(sys.argv) > 1 else "groq"
    update_dataset()
    print(f"🧪 Running every example with {model} (version {APP_VERSION}). This takes a few minutes...")
    results = client.evaluate(
        plan_trip,
        data=DATASET,
        evaluators=[correct_decision, plan_quality],
        experiment_prefix=f"travel-planner-{model}-v{APP_VERSION}",
        metadata={"model": model, "app_version": APP_VERSION},
        max_concurrency=1,  # one trip at a time: free LLM plans have low rate limits
    )
    print(f"\n✅ Done. Compare experiments in LangSmith → Datasets & Experiments → {DATASET}")
