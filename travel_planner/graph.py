"""LANGGRAPH WORKFLOW: connects the LangChain agents.

    START → flight_step → hotel_step → budget_step ──within_budget──► human_approval ──approved──► itinerary_step → END
                              ▲             │                               │
                              └─over_budget─┘                               └──rejected──► END

LangChain builds the agents (agents.py). LangGraph decides the ORDER, carries the SHARED STATE,
and PAUSES for the human. Each step hands a task to one agent and saves its answer in the shared state.
"""

import json
from typing import TypedDict

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from travel_planner.agents import get_agents

MAX_HOTEL_TRIES = 3            # safety limit, so the budget loop can never run forever
APPROVAL_TIMEOUT_SECONDS = 10  # no answer within this time → the trip is rejected automatically


# ------------------------------------------------------------------- shared memory
class TripState(TypedDict, total=False):
    from_city: str       # trip details (given at the start)
    to_city: str
    days: int
    budget: int
    model: str           # which LLM the agents use: "groq" or "gemini" (chosen in the web page)
    TraceID: str         # optional: an id to trace this run
    flight_plan: str     # answer of the Flight agent
    hotel_plan: str      # answer of the Hotel agent
    hotel_tries: int     # how many times the Hotel agent has picked a hotel
    cost: dict           # what calculate_trip_cost returned (via the Budget agent)
    within_budget: bool  # used by check_budget()
    feedback: str        # what the Hotel agent must fix when over budget
    approved: bool       # the human's answer
    itinerary: str       # answer of the Itinerary agent: the final plan


def ask_agent(state: TripState, agent_name: str, title: str, task: str) -> tuple[str, dict]:
    """Give a task to a LangChain agent (running on the model chosen in state["model"]) and show which
    tools it called. Returns its final answer and what each tool returned."""
    agent = get_agents(state.get("model", "groq"))[agent_name]
    print(f"\n{title}")
    result = agent.invoke({"messages": [{"role": "user", "content": task}]})
    tool_results = {}
    for message in result["messages"]:                       # the agent's whole conversation
        for call in getattr(message, "tool_calls", None) or []:
            print(f"   🔧 the LLM decided to call {call['name']}({call['args']})")
        if message.type == "tool":                           # a tool's answer
            tool_results[message.name] = json.loads(message.content)
    answer = result["messages"][-1].text                     # the last message = final answer
    print(f"   ✅ {answer[:200]}{'...' if len(answer) > 200 else ''}")
    return answer, tool_results


# ------------------------------------------------------------------- LangGraph nodes
def flight_step(state: TripState) -> dict:
    task = f"Find flights from {state['from_city']} to {state['to_city']} and back."
    answer, _ = ask_agent(state, "flight_agent", "✈️  FLIGHT AGENT", task)
    return {"flight_plan": answer}


def hotel_step(state: TripState) -> dict:
    feedback = state.get("feedback", "")  # empty the first time; filled by budget_step when over budget
    task = f"Find a hotel in {state['to_city']}.\nFeedback from the Budget agent: {feedback or 'none'}"
    answer, _ = ask_agent(state, "hotel_agent", "🏨 HOTEL AGENT", task)
    return {"hotel_plan": answer, "hotel_tries": state.get("hotel_tries", 0) + 1}


def budget_step(state: TripState) -> dict:
    task = (f"Chosen flights: {state['flight_plan']}\nChosen hotel: {state['hotel_plan']}\n"
            f"Days: {state['days']}\nBudget: ₹{state['budget']}")
    _, tool_results = ask_agent(state, "budget_agent", "💰 BUDGET AGENT", task)

    # The LLM decided how to call the tool; CODE reads the tool's exact numbers to decide the route.
    cost, budget, days = tool_results["calculate_trip_cost"], state["budget"], state["days"]
    if cost["total"] <= budget:
        print(f"   ✅ within budget (₹{cost['total']:,} of ₹{budget:,})")
        return {"cost": cost, "within_budget": True, "feedback": ""}

    over = cost["total"] - budget
    max_per_night = (budget - cost["flights"] - cost["food_and_taxis"]) // (days - 1)
    print(f"   ❌ over budget by ₹{over:,} → sending the Hotel agent back")
    return {"cost": cost, "within_budget": False,
            "feedback": f"That hotel is too expensive: the trip is ₹{over:,} over budget. "
                        f"Pick a hotel that costs at most ₹{max_per_night:,} per night."}


def human_approval(state: TripState) -> dict:
    """HUMAN IN THE LOOP: not an AI agent, a person decides.
    interrupt() PAUSES the graph and sends this question to the person. The checkpointer saves the shared
    memory until main.py / app.py resume it with Command(resume=answer); then interrupt() returns that answer.
    When resumed, this node runs again from the top, so we print only AFTER interrupt()."""
    answer = interrupt({
        "question": "Do you approve this trip plan?",
        "flight_plan": state["flight_plan"],
        "hotel_plan": state["hotel_plan"],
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


def itinerary_step(state: TripState) -> dict:
    task = (f"Days: {state['days']}\nFlights: {state['flight_plan']}\n"
            f"Hotel: {state['hotel_plan']} for {state['days'] - 1} nights\n"
            f"Cost: {state['cost']}\nBudget: ₹{state['budget']}")
    answer, _ = ask_agent(state, "itinerary_agent", "🗺️  ITINERARY AGENT", task)
    return {"itinerary": answer}


# ------------------------------------------------------------------- routing (conditional edges)
def check_budget(state: TripState) -> str:
    if state["within_budget"]:
        return "within_budget"
    if state["hotel_tries"] >= MAX_HOTEL_TRIES:
        print(f"   ⚠️  {MAX_HOTEL_TRIES} hotel tries used: asking the human with the last choice")
        return "within_budget"
    return "over_budget"


def check_approval(state: TripState) -> str:
    return "approved" if state["approved"] else "rejected"


# ------------------------------------------------------------------- the graph
def build_graph():
    graph = StateGraph(TripState)
    graph.add_node("flight_step", flight_step)
    graph.add_node("hotel_step", hotel_step)
    graph.add_node("budget_step", budget_step)
    graph.add_node("human_approval", human_approval)
    graph.add_node("itinerary_step", itinerary_step)

    graph.add_edge(START, "flight_step")
    graph.add_edge("flight_step", "hotel_step")
    graph.add_edge("hotel_step", "budget_step")
    graph.add_conditional_edges("budget_step", check_budget,
                                {"over_budget": "hotel_step", "within_budget": "human_approval"})
    graph.add_conditional_edges("human_approval", check_approval,
                                {"approved": "itinerary_step", "rejected": END})
    graph.add_edge("itinerary_step", END)

    # CHECKPOINTER: saves the shared memory after every step, so the graph can PAUSE at interrupt()
    return graph.compile(checkpointer=InMemorySaver())
