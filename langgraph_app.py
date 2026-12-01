"""Multi-Agent AI demo built with LangGraph.

The workflow is an explicit graph:

    START -> researcher -> writer -> reviewer --(APPROVED or max revisions)--> END
                              ^                    |
                              +------(REVISE)------+

Each node is a specialist agent (see agents/specialists.py). The agents share one
State object; LangGraph passes it from node to node.

Usage:
    python langgraph_app.py
    python langgraph_app.py "Your topic here"
    python langgraph_app.py --graph        # print the graph as a Mermaid diagram
"""

import sys
from typing import TypedDict

from dotenv import load_dotenv

load_dotenv()  # load the API key before the Claude client is created

from langgraph.graph import END, START, StateGraph  # noqa: E402
from rich.panel import Panel  # noqa: E402

from agents.base import console  # noqa: E402
from agents.specialists import researcher, reviewer, writer  # noqa: E402

MAX_REVISIONS = 2
DEFAULT_TOPIC = "How multi-agent AI systems are changing customer support"


# ---- Shared state: the "memory" every agent reads from and writes to ----
class ArticleState(TypedDict, total=False):
    topic: str
    research: str
    draft: str
    feedback: str
    approved: bool
    revisions: int


# ---- Nodes: each one is an agent; it returns only the fields it updates ----
def research_node(state: ArticleState) -> ArticleState:
    notes = researcher.run(f"Topic: {state['topic']}")
    return {"research": notes, "revisions": 0}


def write_node(state: ArticleState) -> ArticleState:
    task = f"Topic: {state['topic']}\n\nResearch notes:\n{state['research']}"
    if state.get("feedback"):
        task += f"\n\nPrevious draft:\n{state['draft']}\n\nReviewer feedback to address:\n{state['feedback']}"
    return {"draft": writer.run(task)}


def review_node(state: ArticleState) -> ArticleState:
    verdict = reviewer.run(f"Draft to review:\n{state['draft']}")
    approved = verdict.strip().upper().startswith("APPROVED")
    return {
        "approved": approved,
        "feedback": verdict,
        "revisions": state.get("revisions", 0) + (0 if approved else 1),
    }


# ---- Routing: decide where to go after the reviewer ----
def route_after_review(state: ArticleState) -> str:
    if state["approved"]:
        console.print("[bold green]Reviewer approved the draft.[/]")
        return "done"
    if state["revisions"] > MAX_REVISIONS:
        console.print("[bold red]Max revisions reached, publishing the latest draft.[/]")
        return "done"
    console.print(f"[bold yellow]Revision {state['revisions']} requested, back to the Writer.[/]")
    return "revise"


# ---- Build the graph ----
def build_graph():
    graph = StateGraph(ArticleState)
    graph.add_node("researcher", research_node)
    graph.add_node("writer", write_node)
    graph.add_node("reviewer", review_node)

    graph.add_edge(START, "researcher")
    graph.add_edge("researcher", "writer")
    graph.add_edge("writer", "reviewer")
    graph.add_conditional_edges("reviewer", route_after_review, {"revise": "writer", "done": END})
    return graph.compile()


def main() -> None:
    app = build_graph()

    if "--graph" in sys.argv:
        print(app.get_graph().draw_mermaid())
        return

    topic = " ".join(sys.argv[1:]) or DEFAULT_TOPIC
    console.print(Panel(topic, title="LangGraph multi-agent run", border_style="blue"))
    final_state = app.invoke({"topic": topic})
    console.print(Panel(final_state["draft"], title="FINAL ARTICLE", border_style="bold green"))


if __name__ == "__main__":
    main()
