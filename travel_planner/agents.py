"""The travel-planning team. Every agent follows the same simple pattern:

    1. read what it needs from the shared memory (the state)
    2. call its tool (flight search, hotel search, calendar, calculator)
    3. let the LLM decide (pick a flight, pick a hotel, ...)
    4. write its result back to the shared memory

Agents never print anything; they emit events that main.py / app.py display.
"""

import json
import operator
from datetime import date, timedelta
from typing import Annotated, TypedDict

from pydantic import BaseModel, Field

from travel_planner import tools
from travel_planner.events import emit
from travel_planner.llm import ask, ask_json

MAX_ROUNDS = 4  # safety limit for re-planning


# =============================================================== SHARED MEMORY
class TripState(TypedDict, total=False):
    goal: str                    # the user's big goal, in plain words
    simulate_disruption: bool    # demo switch: should "the world change"?
    round: int                   # 1 = first plan, 2+ = re-plans
    brief: dict                  # Planner:  origin, destination, days, budget
    schedule: dict               # Calendar: arrive-by / leave-after times
    flight: dict                 # Flight agent's choice
    hotel: dict                  # Hotel agent's choice
    budget: dict                 # Budget agent's check
    instructions: dict           # Planner -> agents, when re-planning
    situation: str               # what went wrong (over budget / flight cancelled)
    cancelled: list              # cancelled flight numbers
    disruption_done: bool
    itinerary: str               # final answer
    notes: Annotated[list[str], operator.add]  # running log; every agent appends, nobody overwrites


def note(agent: str, text: str) -> list[str]:
    emit("memory", agent, text=text)
    return [f"{agent}: {text}"]


def rupees(n: int) -> str:
    return f"₹{n:,}"


# =============================================================== 1. PLANNER (orchestrator)
class TripBrief(BaseModel):
    origin: str = Field(description="City the trip starts from")
    destination: str
    start_date: str = Field(description="First day of the trip, YYYY-MM-DD")
    days: int
    budget_inr: int = Field(description="Total budget in rupees")
    purpose: str


class Replan(BaseModel):
    thinking: str = Field(description="One sentence: what changed and what must be redone")
    redo_flight: bool
    flight_instruction: str = Field(description="Instruction for the Flight agent, empty if not redoing")
    redo_hotel: bool
    hotel_instruction: str = Field(description="Instruction for the Hotel agent, empty if not redoing")


PLANNER_FIRST = """You are the Planner, the team lead of a travel-planning team.
Turn the user's goal into a clear trip brief. If the start city is not mentioned, use the traveller's home city.
If no start date is mentioned, use the next Monday after today."""

PLANNER_REPLAN = """You are the Planner, the team lead of a travel-planning team.
Something changed after the plan was made. Decide the SMALLEST fix: which agents must redo their work
(flight and/or hotel) and give each a short, specific instruction. Do not redo work that is still valid."""


def planner(state: TripState) -> TripState:
    rnd = state.get("round", 0) + 1
    emit("start", "Planner", round=rnd)

    if rnd == 1:  # first time: understand the goal
        traveller = tools.get_traveller()
        emit("tool", "Planner", tool="get_traveller", args={}, result=traveller)
        prompt = f"Today is {date.today():%A %Y-%m-%d}.\nGoal: {state['goal']}\nTraveller profile: {traveller}"
        brief = ask_json(PLANNER_FIRST, prompt, TripBrief).model_dump()
        try:  # trust, but verify: the date must be valid
            date.fromisoformat(brief["start_date"])
        except ValueError:
            brief["start_date"] = (date.today() + timedelta(days=7 - date.today().weekday())).isoformat()
        emit("decision", "Planner", text="Understood the goal", data=brief)
        summary = (f"{brief['origin']} → {brief['destination']}, {brief['days']} days from {brief['start_date']}, "
                   f"budget {rupees(brief['budget_inr'])}")
        return {"round": rnd, "brief": brief, "instructions": {}, "notes": note("Planner", summary)}

    # later rounds: something changed -> re-plan only what is needed
    current = {"flight": state["flight"], "hotel": state["hotel"], "budget": state["budget"]}
    prompt = f"What changed: {state['situation']}\n\nCurrent plan:\n{json.dumps(current, indent=1)}"
    decision = ask_json(PLANNER_REPLAN, prompt, Replan)

    instructions = {}
    if decision.redo_flight:
        instructions["flight"] = decision.flight_instruction
    if decision.redo_hotel:
        instructions["hotel"] = decision.hotel_instruction
    if not instructions:  # safety net: something must change
        key = "flight" if "cancel" in state["situation"].lower() else "hotel"
        instructions[key] = state["situation"]

    emit("decision", "Planner", text=decision.thinking, data=instructions)
    return {"round": rnd, "instructions": instructions,
            "notes": note("Planner", f"Re-plan #{rnd - 1}: redo {', '.join(instructions)}")}


# =============================================================== 2. CALENDAR AGENT
class CalendarPlan(BaseModel):
    must_arrive_by: str = Field(description="Latest arrival time on day 1, HH:MM 24h")
    can_leave_after: str = Field(description="Earliest departure time on the last day, HH:MM 24h")
    meeting_area: str
    summary: str = Field(description="One line describing the meetings")


CALENDAR_PROMPT = """You are the Calendar agent. From the traveller's meetings, work out travel time windows:
- must_arrive_by = 2 hours before the FIRST meeting on day 1 (airport to city takes time)
- can_leave_after = 2 hours after the LAST meeting on the last day
- meeting_area = where most in-person meetings are."""


def calendar_agent(state: TripState) -> TripState:
    brief = state["brief"]
    emit("start", "Calendar agent")
    meetings = tools.get_meetings(brief["destination"], brief["start_date"], brief["days"])
    emit("tool", "Calendar agent", tool="get_meetings",
         args={"city": brief["destination"], "from": brief["start_date"], "days": brief["days"]}, result=meetings)

    plan = ask_json(CALENDAR_PROMPT, f"Trip days: {brief['days']}\nMeetings: {json.dumps(meetings)}", CalendarPlan)
    schedule = plan.model_dump() | {"meetings": meetings}
    emit("decision", "Calendar agent", text=plan.summary, data=plan.model_dump())
    text = f"arrive by {plan.must_arrive_by} on day 1, leave after {plan.can_leave_after} on day {brief['days']}"
    return {"schedule": schedule, "notes": note("Calendar agent", text)}


# =============================================================== 3. FLIGHT AGENT
class FlightChoice(BaseModel):
    outbound_flight_no: str
    return_flight_no: str
    reason: str


FLIGHT_PROMPT = """You are the Flight agent. Pick one outbound and one return flight from the options.
All options already fit the meeting times. Prefer the cheapest, unless the Planner's instruction says otherwise.
Use flight numbers exactly as given."""


def flight_agent(state: TripState) -> TripState:
    brief, schedule = state["brief"], state["schedule"]
    cancelled = state.get("cancelled", [])
    instruction = state.get("instructions", {}).get("flight", "Find the best flights.")
    emit("start", "Flight agent", task=instruction)

    first_day, last_day = tools.trip_dates(brief["start_date"], brief["days"])

    outbound = tools.search_flights(brief["origin"], brief["destination"], first_day,
                                    arrive_before=schedule["must_arrive_by"], exclude=cancelled)
    emit("tool", "Flight agent", tool="search_flights",
         args={"route": f"{brief['origin']} → {brief['destination']}", "date": first_day,
               "arrive_before": schedule["must_arrive_by"], "exclude": cancelled}, result=outbound)
    inbound = tools.search_flights(brief["destination"], brief["origin"], last_day,
                                   depart_after=schedule["can_leave_after"], exclude=cancelled)
    emit("tool", "Flight agent", tool="search_flights",
         args={"route": f"{brief['destination']} → {brief['origin']}", "date": last_day,
               "depart_after": schedule["can_leave_after"]}, result=inbound)
    if not outbound or not inbound:
        raise RuntimeError("No flights fit the schedule.")

    prompt = f"Planner's instruction: {instruction}\nOutbound options: {json.dumps(outbound)}\nReturn options: {json.dumps(inbound)}"
    choice = ask_json(FLIGHT_PROMPT, prompt, FlightChoice)
    # trust, but verify: only accept flights that really are in the options
    out = next((f for f in outbound if f["flight_no"] == choice.outbound_flight_no), min(outbound, key=lambda f: f["price"]))
    ret = next((f for f in inbound if f["flight_no"] == choice.return_flight_no), min(inbound, key=lambda f: f["price"]))

    flight = {"outbound": out, "return": ret, "cost": out["price"] + ret["price"], "reason": choice.reason}
    emit("decision", "Flight agent", text=choice.reason, data=flight)
    text = f"{out['flight_no']} ({out['departs']}→{out['arrives']}) + {ret['flight_no']} ({ret['departs']}→{ret['arrives']}) = {rupees(flight['cost'])}"
    return {"flight": flight, "notes": note("Flight agent", text)}


# =============================================================== 4. HOTEL AGENT
class HotelChoice(BaseModel):
    hotel_name: str
    reason: str


HOTEL_PROMPT = """You are the Hotel agent for a business traveller.
Prefer a hotel close to the meetings with a good rating, but follow the Planner's instruction (for example a price limit).
Use the hotel name exactly as given."""


def hotel_agent(state: TripState) -> TripState:
    brief, schedule = state["brief"], state["schedule"]
    instruction = state.get("instructions", {}).get("hotel", "Find the best hotel for this trip.")
    emit("start", "Hotel agent", task=instruction)

    check_in, check_out = tools.trip_dates(brief["start_date"], brief["days"])
    hotels = tools.search_hotels(brief["destination"], check_in, check_out)
    emit("tool", "Hotel agent", tool="search_hotels",
         args={"city": brief["destination"], "check_in": check_in, "check_out": check_out}, result=hotels)
    if not hotels:
        raise RuntimeError(f"No hotels found in {brief['destination']}.")

    nights = brief["days"] - 1
    prompt = (f"Planner's instruction: {instruction}\nMeetings are in: {schedule['meeting_area']}\n"
              f"Nights: {nights}. Total trip budget: {rupees(brief['budget_inr'])}\nOptions: {json.dumps(hotels)}")
    choice = ask_json(HOTEL_PROMPT, prompt, HotelChoice)
    pick = next((h for h in hotels if h["name"] == choice.hotel_name), hotels[0])

    hotel = pick | {"nights": nights, "reason": choice.reason}
    emit("decision", "Hotel agent", text=choice.reason, data=hotel)
    text = f"{pick['name']} ({pick['area']}, {pick['rating']}★) {rupees(pick['price_per_night'])}/night × {nights}"
    return {"hotel": hotel, "notes": note("Hotel agent", text)}


# =============================================================== 5. BUDGET AGENT
BUDGET_PROMPT = """You are the Budget agent. The trip is over budget.
In one or two sentences, suggest the simplest change (cheaper hotel or cheaper flight) that would fit the budget.
Name the specific option and its price. Do not calculate a new total (the calculator will check it)."""


def budget_agent(state: TripState) -> TripState:
    brief, flight, hotel = state["brief"], state["flight"], state["hotel"]
    emit("start", "Budget agent")

    costs = tools.budget_breakdown(flight["cost"], hotel["price_per_night"], hotel["nights"], brief["days"])
    emit("tool", "Budget agent", tool="budget_breakdown", args={}, result=costs)

    limit = brief["budget_inr"]
    within = costs["total"] <= limit
    budget = costs | {"limit": limit, "within_budget": within}
    if within:
        emit("decision", "Budget agent", text=f"Within budget: {rupees(costs['total'])} of {rupees(limit)}", data=budget)
        return {"budget": budget, "situation": "",
                "notes": note("Budget agent", f"total {rupees(costs['total'])} ✓ within {rupees(limit)}")}

    over = costs["total"] - limit
    check_in, check_out = tools.trip_dates(brief["start_date"], brief["days"])
    other_hotels = tools.search_hotels(brief["destination"], check_in, check_out)
    advice = ask(BUDGET_PROMPT, f"Budget {rupees(limit)}. Costs: {json.dumps(costs)}. Over by {rupees(over)}.\n"
                                f"Flight: {json.dumps(flight)}\nHotel: {json.dumps(hotel)}\nOther hotels: {json.dumps(other_hotels)}")
    emit("decision", "Budget agent", text=f"Over budget by {rupees(over)}. {advice}", data=budget)
    return {"budget": budget, "situation": f"Trip is over budget by {rupees(over)}. Budget agent advice: {advice}",
            "notes": note("Budget agent", f"total {rupees(costs['total'])} ✗ over budget by {rupees(over)}")}


# =============================================================== 6. THE WORLD CHANGES
def world_watch(state: TripState) -> TripState:
    """After the plan is ready, keep watching. In the demo we simulate one airline cancellation."""
    emit("start", "World watch")
    if state.get("simulate_disruption") and not state.get("disruption_done"):
        flight_no = state["flight"]["outbound"]["flight_no"]
        event = f"Airline alert: your day-1 flight {flight_no} has been CANCELLED."
        emit("world", "World watch", text=event, changed=True)
        return {"situation": event, "disruption_done": True,
                "cancelled": state.get("cancelled", []) + [flight_no], "notes": note("World watch", event)}

    emit("world", "World watch", text="Nothing changed. The plan is still valid.", changed=False)
    return {"situation": ""}


# =============================================================== 7. GOAL ACHIEVED
ITINERARY_PROMPT = """Write the final trip itinerary for the traveller: a short day-by-day plan (flights, hotel, meetings)
followed by a cost summary. Use only the facts given. Keep it under 180 words, in Markdown."""


def goal_achieved(state: TripState) -> TripState:
    emit("start", "Goal achieved")
    facts = {k: state[k] for k in ("brief", "schedule", "flight", "hotel", "budget")}
    itinerary = ask(ITINERARY_PROMPT, json.dumps(facts, indent=1))
    emit("final", "Goal achieved", itinerary=itinerary, rounds=state["round"], notes=state["notes"])
    return {"itinerary": itinerary}
