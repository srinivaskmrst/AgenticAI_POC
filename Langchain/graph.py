"""LANGGRAPH WORKFLOW: connects the LangChain agents.

    START → flight_step → hotel_step → budget_step → END

LangChain builds the agents (agents.py). LangGraph decides the ORDER and carries the SHARED STATE.
Each step (node) hands a task to one LangChain agent and saves its answer in the shared state.
"""

from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from agents import budget_agent, flight_agent, hotel_agent


class TripState(TypedDict, total=False):
    request: str        # what the user asked for
    flight_plan: str    # answer of the Flight agent
    hotel_plan: str     # answer of the Hotel agent
    final_plan: str     # answer of the Budget agent


def ask_agent(agent, name: str, task: str) -> str:
    """Give a task to a LangChain agent, show which tools it called, and return its final answer."""
    print(f"\n🤖 {name}")
    result = agent.invoke({"messages": [{"role": "user", "content": task}]})
    for message in result["messages"]:                       # the agent's whole conversation
        for call in getattr(message, "tool_calls", []) or []:
            print(f"   🔧 the LLM decided to call {call['name']}({call['args']})")
    answer = result["messages"][-1].content                  # the last message = final answer
    print(f"   ✅ {answer[:200]}{'...' if len(answer) > 200 else ''}")
    return answer


# ------------------------------------------------------------------- LangGraph nodes
def flight_step(state: TripState) -> dict:
    task = f"Trip request: {state['request']}\nThe traveller lives in Bengaluru."
    return {"flight_plan": ask_agent(flight_agent, "Flight agent", task)}


def hotel_step(state: TripState) -> dict:
    task = f"Trip request: {state['request']}\nChosen flights: {state['flight_plan']}"
    return {"hotel_plan": ask_agent(hotel_agent, "Hotel agent", task)}


def budget_step(state: TripState) -> dict:
    task = (f"Trip request: {state['request']}\nChosen flights: {state['flight_plan']}\n"
            f"Chosen hotel: {state['hotel_plan']}")
    return {"final_plan": ask_agent(budget_agent, "Budget agent", task)}


def build_graph():
    graph = StateGraph(TripState)
    graph.add_node("flight_step", flight_step)
    graph.add_node("hotel_step", hotel_step)
    graph.add_node("budget_step", budget_step)

    graph.add_edge(START, "flight_step")
    graph.add_edge("flight_step", "hotel_step")
    graph.add_edge("hotel_step", "budget_step")
    graph.add_edge("budget_step", END)
    return graph.compile()
