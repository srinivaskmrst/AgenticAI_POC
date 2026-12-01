"""AGENTS: each agent has ONE job.

Every agent works the same way:
    1. READ  what it needs from the shared memory
    2. USE   a tool to get facts
    3. THINK with the LLM to make a decision
    4. WRITE its result back to the shared memory
"""

from typing import TypedDict

from travel_planner import tools
from travel_planner.llm import ask_llm


# ---------------------------------------------------------------------------
# SHARED MEMORY: one dictionary that every agent can read and write.
# Agents never talk to each other directly; they talk through this memory.
# ---------------------------------------------------------------------------
class TripState(TypedDict, total=False):
    goal: str          # what the user asked for
    trip: dict         # written by Planner:      from, to, days, budget
    flight: dict       # written by Flight agent: chosen flights + price
    hotel: dict        # written by Hotel agent:  chosen hotel
    total_cost: int    # written by Budget agent
    feedback: str      # written by Budget agent: what went wrong (empty = all good)
    redo: str          # written by Planner when re-planning: "flight" or "hotel"
    instruction: str   # written by Planner when re-planning: what to do differently
    round: int         # how many times the Planner has planned


# ---------------------------------------------------------------------------
# 1. PLANNER: the team lead. Understands the goal, and re-plans if something goes wrong.
# ---------------------------------------------------------------------------
def planner(state: TripState) -> dict:
    round_no = state.get("round", 0) + 1

    if round_no == 1:  # first time: understand the goal
        trip = ask_llm(
            'You are a travel planner. Extract the trip from the goal. The traveller lives in Bengaluru. '
            'JSON keys: "from" (city), "to" (city), "days" (number), "budget" (number, in rupees).',
            state["goal"],
        )
        print(f"🧭 Planner: {trip['from']} → {trip['to']}, {trip['days']} days, budget ₹{trip['budget']:,}")
        return {"trip": trip, "round": round_no}

    # later rounds: the Budget agent reported a problem -> decide what to redo
    decision = ask_llm(
        'You are a travel planner. The plan has a problem. Decide which ONE agent should redo its work: '
        'to save money, pick the agent responsible for the biggest cost. '
        'JSON keys: "redo" ("flight" or "hotel"), "instruction" (short instruction for that agent).',
        f"Problem: {state['feedback']}\nCurrent flight: {state['flight']}\nCurrent hotel: {state['hotel']}",
    )
    print(f"🧭 Planner (re-plan): ask the {decision['redo']} agent to: {decision['instruction']}")
    return {"redo": decision["redo"], "instruction": decision["instruction"], "round": round_no}


# ---------------------------------------------------------------------------
# 2. FLIGHT AGENT: picks the flights.
# ---------------------------------------------------------------------------
def flight_agent(state: TripState) -> dict:
    trip = state["trip"]                                                    # 1. READ
    outbound = tools.search_flights(trip["from"], trip["to"])              # 2. USE TOOL
    inbound = tools.search_flights(trip["to"], trip["from"])

    choice = ask_llm(                                                       # 3. THINK
        'You are a flight booking agent. Pick one outbound and one return flight. Prefer cheaper flights. '
        'JSON keys: "outbound" (flight_no), "return" (flight_no), "reason" (one sentence).',
        f"Outbound options: {outbound}\nReturn options: {inbound}\nExtra instruction: {state.get('instruction', 'none')}",
    )
    out = next(f for f in outbound if f["flight_no"] == choice["outbound"])
    back = next(f for f in inbound if f["flight_no"] == choice["return"])
    price = out["price"] + back["price"]

    print(f"✈️  Flight agent: {out['flight_no']} + {back['flight_no']} = ₹{price:,}  ({choice['reason']})")
    return {"flight": {"outbound": out["flight_no"], "return": back["flight_no"], "price": price}}  # 4. WRITE


# ---------------------------------------------------------------------------
# 3. HOTEL AGENT: picks the hotel.
# ---------------------------------------------------------------------------
def hotel_agent(state: TripState) -> dict:
    trip = state["trip"]                                                    # 1. READ
    hotels = tools.search_hotels(trip["to"])                               # 2. USE TOOL

    choice = ask_llm(                                                       # 3. THINK
        'You are a hotel booking agent for a business traveller. Prefer a well-rated hotel close to the office, '
        'but always follow the extra instruction if there is one. '
        'JSON keys: "hotel" (exact hotel name), "reason" (one sentence).',
        f"Hotel options: {hotels}\nExtra instruction: {state.get('instruction', 'none')}",
    )
    hotel = next(h for h in hotels if h["name"] == choice["hotel"])

    print(f"🏨 Hotel agent: {hotel['name']} at ₹{hotel['price_per_night']:,}/night  ({choice['reason']})")
    return {"hotel": hotel}                                                 # 4. WRITE


# ---------------------------------------------------------------------------
# 4. BUDGET AGENT: checks the cost. Only maths is needed here, so it uses a tool and no LLM.
# ---------------------------------------------------------------------------
def budget_agent(state: TripState) -> dict:
    trip, flight, hotel = state["trip"], state["flight"], state["hotel"]   # 1. READ
    total = tools.calculate_trip_cost(flight["price"], hotel["price_per_night"], trip["days"])  # 2. USE TOOL

    if total <= trip["budget"]:
        print(f"💰 Budget agent: total ₹{total:,} ✅ within budget ₹{trip['budget']:,}")
        return {"total_cost": total, "feedback": ""}                       # 4. WRITE (all good)

    over = total - trip["budget"]
    hotel_cost = hotel["price_per_night"] * (trip["days"] - 1)
    print(f"💰 Budget agent: total ₹{total:,} ❌ over budget by ₹{over:,}")
    return {"total_cost": total,
            "feedback": f"Trip costs ₹{total:,}, which is ₹{over:,} over the budget. "
                        f"Flights cost ₹{flight['price']:,}, the hotel costs ₹{hotel_cost:,}."}
