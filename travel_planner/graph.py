r"""The workflow: which agent runs next.

    One big goal
        │
     Planner ◄──────────────────────────────────────────┐  re-plans by itself when
        │ (first time)                                  │  the budget breaks or
     Calendar agent                                     │  the world changes
      ┌─┴──────────────┐  (in parallel)                 │
  Flight agent     Hotel agent                          │
      └─┬──────────────┘                                │
     Budget agent ──── over budget? ────────────────────┤
        │ ok                                            │
     World watch ───── something changed? ──────────────┘
        │ no
     Goal achieved
"""

from langgraph.graph import END, START, StateGraph

from travel_planner.agents import (
    MAX_ROUNDS, TripState, budget_agent, calendar_agent, flight_agent,
    goal_achieved, hotel_agent, planner, world_watch,
)


def after_planner(state: TripState):
    """First round: start with the calendar. Re-plans: run only the agents the Planner picked."""
    if state["round"] == 1:
        return "calendar_agent"
    return [f"{agent}_agent" for agent in state["instructions"]]  # e.g. ["flight_agent"]


def after_budget(state: TripState) -> str:
    if state["budget"]["within_budget"] or state["round"] >= MAX_ROUNDS:
        return "ok"
    return "replan"


def after_world_watch(state: TripState) -> str:
    if state["situation"] and state["round"] < MAX_ROUNDS:
        return "replan"
    return "done"


def build_graph():
    g = StateGraph(TripState)
    g.add_node("planner", planner)
    g.add_node("calendar_agent", calendar_agent)
    g.add_node("flight_agent", flight_agent)
    g.add_node("hotel_agent", hotel_agent)
    g.add_node("budget_agent", budget_agent)
    g.add_node("world_watch", world_watch)
    g.add_node("goal_achieved", goal_achieved)

    g.add_edge(START, "planner")
    g.add_conditional_edges("planner", after_planner, ["calendar_agent", "flight_agent", "hotel_agent"])
    g.add_edge("calendar_agent", "flight_agent")   # calendar -> flight and hotel run in parallel
    g.add_edge("calendar_agent", "hotel_agent")
    g.add_edge("flight_agent", "budget_agent")     # budget waits for both
    g.add_edge("hotel_agent", "budget_agent")
    g.add_conditional_edges("budget_agent", after_budget, {"ok": "world_watch", "replan": "planner"})
    g.add_conditional_edges("world_watch", after_world_watch, {"replan": "planner", "done": "goal_achieved"})
    g.add_edge("goal_achieved", END)
    return g.compile()


def run_trip(goal: str, simulate_disruption: bool = True) -> dict:
    """Run the whole team on one goal and return the final shared memory."""
    return build_graph().invoke({"goal": goal, "simulate_disruption": simulate_disruption, "notes": []},
                                {"recursion_limit": 60})
