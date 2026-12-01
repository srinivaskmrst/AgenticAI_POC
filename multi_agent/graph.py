r"""Wires the agents into the flow from Flow_Visual_Diagrams/3. Multi_Agents.html.

    User -> Orchestrator --(parallel)--> Research agent --+
                 ^       \-------------> Data agent -----+--> Writer -> Reviewer --Yes--> Final answer
                 |                                                         |
                 +---------------------- No (feedback loop) ---------------+
"""

from langgraph.graph import END, START, StateGraph
from langgraph.types import Send

from multi_agent.agents import (
    MAX_ROUNDS, ORANGE, TeamState, console, data_agent, final_answer,
    orchestrator, research_agent, reviewer, writer_agent,
)

WORKER_NODES = {"research": "research_agent", "data": "data_agent"}


def assign_tasks(state: TeamState):
    """After planning: send every task to its specialist at the same time (fan-out)."""
    if not state["plan"]:
        return "writer"  # nothing new to find: go straight to re-writing
    return [
        Send(WORKER_NODES[t["agent"]], {"request": state["request"], "task": t["task"], "memory": state["memory"]})
        for t in state["plan"]
    ]


def after_review(state: TeamState) -> str:
    """The feedback loop: approved -> answer; not approved -> back to the orchestrator."""
    if state["review"]["approved"]:
        return "approved"
    if state["round"] >= MAX_ROUNDS:
        console.print(f"[bold {ORANGE}]Max rounds reached: returning the latest draft.[/]")
        return "approved"
    console.print(f"[bold {ORANGE}]Not good enough: back to the Orchestrator with notes.[/]")
    return "retry"


def build_graph():
    g = StateGraph(TeamState)
    g.add_node("orchestrator", orchestrator)
    g.add_node("research_agent", research_agent)
    g.add_node("data_agent", data_agent)
    g.add_node("writer", writer_agent)
    g.add_node("reviewer", reviewer)
    g.add_node("final_answer", final_answer)

    g.add_edge(START, "orchestrator")
    g.add_conditional_edges("orchestrator", assign_tasks, ["research_agent", "data_agent", "writer"])
    g.add_edge("research_agent", "writer")   # both specialists hand their results to the writer
    g.add_edge("data_agent", "writer")
    g.add_edge("writer", "reviewer")
    g.add_conditional_edges("reviewer", after_review, {"approved": "final_answer", "retry": "orchestrator"})
    g.add_edge("final_answer", END)
    return g.compile()
