"""Travel planner: multi-agent AI demo (terminal version).

    python main.py                                   # default goal, with a simulated flight cancellation
    python main.py "Plan my 2-day Delhi trip under ₹30,000"
    python main.py --calm                            # no simulated cancellation
    python main.py --graph                           # print the workflow as a Mermaid diagram
"""

import sys

from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel

from travel_planner import events
from travel_planner.graph import build_graph, run_trip
from travel_planner.tools import DATA_SOURCE

DEFAULT_GOAL = "Plan my 3-day Delhi business trip under ₹40,000."
COLOURS = {"Planner": "cyan", "Calendar agent": "magenta", "Flight agent": "blue", "Hotel agent": "green",
           "Budget agent": "yellow", "World watch": "red", "Goal achieved": "bold green"}
console = Console()


def show(event: dict) -> None:
    """Print each event the agents emit."""
    kind, agent = event["kind"], event["agent"]
    colour = COLOURS.get(agent, "white")
    if kind == "start":
        if agent == "Planner":
            console.rule(f"[bold cyan]Round {event['round']}")
        console.print(f"[bold {colour}]▶ {agent}[/]" + (f"  [dim]{event['task']}[/]" if event.get("task") else ""))
    elif kind == "tool":
        console.print(f"   [dim]🔧 {event['tool']}({event['args']}) → {len(event['result']) if isinstance(event['result'], list) else event['result']}"
                      f"{' result(s)' if isinstance(event['result'], list) else ''}[/]")
    elif kind == "decision":
        console.print(f"   [{colour}]💡 {event['text']}[/]")
    elif kind == "memory":
        console.print(f"   [dim]📝 shared memory ← {event['text']}[/]")
    elif kind == "world":
        style = "bold red" if event["changed"] else "dim"
        console.print(f"   [{style}]🌍 {event['text']}[/]")
    elif kind == "notice":
        console.print(f"   [dim]⏳ {event['text']}[/]")
    elif kind == "final":
        console.print(Panel(Markdown(event["itinerary"]), title="🎯 Goal achieved", border_style="green"))


def main() -> None:
    if "--graph" in sys.argv:
        print(build_graph().get_graph().draw_mermaid())
        return
    goal = " ".join(a for a in sys.argv[1:] if not a.startswith("--")) or DEFAULT_GOAL
    console.print(Panel(goal, title=f"One big goal  ·  data source: {DATA_SOURCE}", border_style="blue"))
    events.subscribe(show)
    run_trip(goal, simulate_disruption="--calm" not in sys.argv)


if __name__ == "__main__":
    main()
