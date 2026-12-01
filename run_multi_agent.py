"""Multi-agent demo (LangGraph) matching Flow_Visual_Diagrams/3. Multi_Agents.html.

Usage:
    python run_multi_agent.py                         # default request from the diagram
    python run_multi_agent.py "Your request here"
    python run_multi_agent.py --graph                 # print the graph as a Mermaid diagram
"""

import sys

from dotenv import load_dotenv

load_dotenv()  # load the API key before the Claude client is created

from rich.panel import Panel  # noqa: E402

from multi_agent.agents import console  # noqa: E402
from multi_agent.graph import build_graph  # noqa: E402
from multi_agent.setup_data import DB_PATH, setup  # noqa: E402

DEFAULT_REQUEST = "Compare our Q3 sales with the market trend and write a short report."


def main() -> None:
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    app = build_graph()

    if "--graph" in sys.argv:
        print(app.get_graph().draw_mermaid())
        return
    if not DB_PATH.exists():
        setup()

    request = " ".join(args) or DEFAULT_REQUEST
    console.print(Panel(request, title="You ask", border_style="#38bdf8"))
    app.invoke({"request": request, "memory": [f"Request: {request}"]}, {"recursion_limit": 50})


if __name__ == "__main__":
    main()
