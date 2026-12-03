"""AGENTS: in LangGraph, an agent is just a function (a NODE).

Every agent does the same 4 steps:
    1. READ   what it needs from the shared memory (state)
    2. CALL   a function to get facts          <- our code calls it directly
    3. DECIDE with the LLM
    4. WRITE  its result back to the shared memory (by returning a dict)
"""

from typing import TypedDict

from langgraph.types import interrupt

from travel_planner.llm import ask_llm, ask_llm_json
from travel_planner.tools import calculate_trip_cost, search_flights, search_hotels


# ---------------------------------------------------------------------------
# SHARED MEMORY: one dictionary that LangGraph passes from agent to agent.
# ---------------------------------------------------------------------------
class TripState(TypedDict, total=False):
    from_city: str    # trip details (given at the start)
    to_city: str
    days: int
    TraceID : str
    budget: int
    flights: dict        # written by the Flight agent
    hotel: dict          # written by the Hotel agent
    hotel_tries: int     # written by the Hotel agent: how many times it has picked a hotel
    cost: dict           # written by the Budget agent
    within_budget: bool  # written by the Budget agent: used by check_budget() in graph.py
    feedback: str        # written by the Budget agent: what the Hotel agent must fix
    approved: bool       # written by the Human approval step
    itinerary: str       # written by the Itinerary agent: the final plan


# ---------------------------------------------------------------------------
# 1. FLIGHT AGENT
# ---------------------------------------------------------------------------
def flight_agent(state: TripState) -> dict:
    print("\n✈️  FLIGHT AGENT")

    # 1. READ
    from_city, to_city = state["from_city"], state["to_city"]

    # 2. CALL the function directly
    outbound = search_flights(from_city, to_city)
    inbound = search_flights(to_city, from_city)
    print(f"   📞 search_flights('{from_city}', '{to_city}') → {[f['flight_no'] for f in outbound]}")
    print(f"   📞 search_flights('{to_city}', '{from_city}') → {[f['flight_no'] for f in inbound]}")

    # 3. DECIDE with the LLM
    choice = ask_llm_json(
        'You are the Flight agent. Pick one outbound and one return flight. Prefer the cheapest. '
        'JSON keys: "outbound" (flight_no), "return" (flight_no), "reason" (one sentence).',
        f"Outbound flights: {outbound}\nReturn flights: {inbound}",
    )
    out = next(f for f in outbound if f["flight_no"] == choice["outbound"])
    back = next(f for f in inbound if f["flight_no"] == choice["return"])
    print(f"   🧠 LLM decided: {out['flight_no']} + {back['flight_no']}  ({choice['reason']})")

    # 4. WRITE
    return {"flights": {"outbound": out["flight_no"], "return": back["flight_no"],
                        "total": out["price"] + back["price"]}}


# ---------------------------------------------------------------------------
# 2. HOTEL AGENT
# ---------------------------------------------------------------------------
def hotel_agent(state: TripState) -> dict:
    print("\n🏨 HOTEL AGENT")

    # 1. READ (feedback is empty the first time; filled by the Budget agent if we were over budget)
    to_city = state["to_city"]
    feedback = state.get("feedback", "")
    tries = state.get("hotel_tries", 0) + 1
    if feedback:
        print(f"   📨 feedback: {feedback}")

    # 2. CALL the function directly
    hotels = search_hotels(to_city)
    print(f"   📞 search_hotels('{to_city}') → {[h['name'] for h in hotels]}")

    # 3. DECIDE with the LLM
    choice = ask_llm_json(
        'You are the Hotel agent for a business traveller. Pick the best-rated hotel closest to the office. '
        'If there is feedback from the Budget agent, you MUST follow it. '
        'JSON keys: "hotel" (exact name), "reason" (one sentence).',
        f"Hotels: {hotels}\nFeedback from the Budget agent: {feedback or 'none'}",
    )
    hotel = next(h for h in hotels if h["name"] == choice["hotel"])
    print(f"   🧠 LLM decided: {hotel['name']} at ₹{hotel['price_per_night']:,}/night  ({choice['reason']})")

    # 4. WRITE
    return {"hotel": {"name": hotel["name"], "price_per_night": hotel["price_per_night"]},
            "hotel_tries": tries}


# ---------------------------------------------------------------------------
# 3. BUDGET AGENT
# ---------------------------------------------------------------------------
def budget_agent(state: TripState) -> dict:
    print("\n💰 BUDGET AGENT")

    # 1. READ (what the Flight and Hotel agents wrote)
    flights, hotel, days, budget = state["flights"], state["hotel"], state["days"], state["budget"]

    # 2. CALL the function directly (maths is done by code, never by the LLM)
    cost = calculate_trip_cost(flights["total"], hotel["price_per_night"], days)
    print(f"   📞 calculate_trip_cost({flights['total']}, {hotel['price_per_night']}, {days}) → total ₹{cost['total']:,}")

    # 3. DECIDE: a simple rule is enough here, so no LLM is needed
    if cost["total"] <= budget:
        print(f"   ✅ within budget (₹{cost['total']:,} of ₹{budget:,})")
        return {"cost": cost, "within_budget": True, "feedback": ""}           # 4. WRITE

    # over budget: work out how much the hotel may cost per night, and tell the Hotel agent
    over = cost["total"] - budget
    max_per_night = (budget - flights["total"] - cost["food_and_taxis"]) // (days - 1)
    feedback = (f"{hotel['name']} is too expensive: the trip is ₹{over:,} over budget. "
                f"Pick a hotel that costs at most ₹{max_per_night:,} per night.")
    print(f"   ❌ over budget by ₹{over:,} → sending the Hotel agent back")
    return {"cost": cost, "within_budget": False, "feedback": feedback}        # 4. WRITE


# ---------------------------------------------------------------------------
# HUMAN APPROVAL (human in the loop): not an AI agent, a person decides.
# ---------------------------------------------------------------------------
APPROVAL_TIMEOUT_SECONDS = 10  # no answer within this time → the trip is rejected automatically


def human_approval(state: TripState) -> dict:
    # interrupt() PAUSES the graph here and sends this question to the person.
    # The graph waits (its memory is saved by the checkpointer) until it is resumed with
    # Command(resume=answer). Then interrupt() returns that answer and the code continues.
    # Note: when resumed, this node runs again from the top, so we print only AFTER interrupt().
    # interrupt() itself never times out: the caller (main.py / app.py) waits at most
    # "timeout_seconds", then resumes with {"approved": False, "timed_out": True}.
    answer = interrupt({
        "question": "Do you approve this trip plan?",
        "flights": state["flights"],
        "hotel": state["hotel"],
        "total_cost": state["cost"]["total"],
        "budget": state["budget"],
        "timeout_seconds": APPROVAL_TIMEOUT_SECONDS,
    })

    print("\n🙋 HUMAN APPROVAL")
    if answer["approved"]:
        print("   ✅ approved by the traveller")
    elif answer.get("timed_out"):
        print(f"   ⏰ no answer within {APPROVAL_TIMEOUT_SECONDS} seconds: rejected automatically")
    else:
        print("   ❌ rejected by the traveller: stopping here")
    return {"approved": answer["approved"]}


# ---------------------------------------------------------------------------
# 4. ITINERARY AGENT
# ---------------------------------------------------------------------------
def itinerary_agent(state: TripState) -> dict:
    print("\n🗺️  ITINERARY AGENT")

    # 1. READ (everything the other agents wrote)
    flights, hotel, cost, days, budget = (state["flights"], state["hotel"], state["cost"],
                                          state["days"], state["budget"])

    # 2. no function needed: everything is already in the shared memory

    # 3. DECIDE with the LLM: write the final plan
    itinerary = ask_llm(
        "You are the Itinerary agent. Write a short day-by-day trip plan with the flights and hotel, "
        "then the cost breakdown exactly as given and whether it fits the budget. Do not calculate anything.",
        f"Days: {days}\nFlights: {flights}\nHotel: {hotel} for {days - 1} nights\nCost: {cost}\nBudget: ₹{budget}",
    )
    print("   🧠 LLM wrote the itinerary")

    # 4. WRITE
    return {"itinerary": itinerary}
