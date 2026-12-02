"""WORKFLOW: LangGraph connects the agents.

    START → flight_agent → hotel_agent → budget_agent ──within_budget──► itinerary_agent → END
                                ▲              │
                                └─over_budget──┘
"""

from langgraph.graph import END, START, StateGraph

from travel_planner.agents import TripState, budget_agent, flight_agent, hotel_agent, itinerary_agent

MAX_HOTEL_TRIES = 3  # safety limit, so the loop can never run forever


def check_budget(state: TripState) -> str:
    """Runs after the Budget agent. Returns a label; the dict in add_conditional_edges maps it to the next node."""
    if state["within_budget"]:
        return "within_budget"
    if state["hotel_tries"] >= MAX_HOTEL_TRIES:
        print(f"   ⚠️  {MAX_HOTEL_TRIES} hotel tries used: continuing with the last choice")
        return "within_budget"
    return "over_budget"


def build_graph():
    graph = StateGraph(TripState)          # the shared memory every agent reads and writes

    # NODES: each agent is a node
    graph.add_node("flight_agent", flight_agent)
    graph.add_node("hotel_agent", hotel_agent)
    graph.add_node("budget_agent", budget_agent)
    graph.add_node("itinerary_agent", itinerary_agent)

    # EDGES: the order they run in
    graph.add_edge(START, "flight_agent")
    graph.add_edge("flight_agent", "hotel_agent")
    graph.add_edge("hotel_agent", "budget_agent")

    graph.add_conditional_edges("budget_agent", 
                                check_budget,
                                {"over_budget": "hotel_agent", "within_budget": "itinerary_agent"})
    graph.add_edge("itinerary_agent", END)


    return graph.compile()
