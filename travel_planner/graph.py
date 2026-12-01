"""WORKFLOW: decides which agent runs next (built with LangGraph).

    START
      │
   Planner ◄──────────────┐
      │                   │ over budget? -> re-plan
   ┌──┴──────────┐        │
 Flight agent  Hotel agent│   (round 1: both run at the same time)
   └──┬──────────┘        │
   Budget agent ──────────┘
      │ within budget
     END
"""

from langgraph.graph import END, START, StateGraph

from travel_planner.agents import TripState, budget_agent, flight_agent, hotel_agent, planner


def after_planner(state: TripState):
    """Round 1: run Flight and Hotel agents together. Re-plan: run only the agent the Planner chose."""
    if state["round"] == 1:
        return ["flight_agent", "hotel_agent"]
    return [state["redo"] + "_agent"]          # "flight_agent" or "hotel_agent"


def after_budget(state: TripState):
    """Within budget -> finished. Over budget -> back to the Planner (max 3 rounds)."""
    if state["feedback"] and state["round"] < 3:
        return "planner"
    return END


def build_graph():
    graph = StateGraph(TripState)

    # the agents (nodes)
    graph.add_node("planner", planner)
    graph.add_node("flight_agent", flight_agent)
    graph.add_node("hotel_agent", hotel_agent)
    graph.add_node("budget_agent", budget_agent)

    # the order they run in (edges)
    graph.add_edge(START, "planner")
    graph.add_conditional_edges("planner", after_planner, ["flight_agent", "hotel_agent"])
    graph.add_edge("flight_agent", "budget_agent")
    graph.add_edge("hotel_agent", "budget_agent")
    graph.add_conditional_edges("budget_agent", after_budget, ["planner", END])

    return graph.compile()
