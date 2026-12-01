"""Multi-Agent AI demo: Orchestrator + Researcher + Writer + Reviewer.

Usage:
    python main.py                      # uses the default topic
    python main.py "Your topic here"
"""

import sys

from dotenv import load_dotenv

load_dotenv()  # load ANTHROPIC_API_KEY from .env before the client is created

from rich.panel import Panel  # noqa: E402

from agents.base import console  # noqa: E402
from agents.orchestrator import run_orchestrator  # noqa: E402

DEFAULT_TOPIC = "How multi-agent AI systems are changing customer support"


def main() -> None:
    topic = " ".join(sys.argv[1:]) or DEFAULT_TOPIC
    goal = f"Produce a short, reviewed article on: {topic}"
    final = run_orchestrator(goal)
    console.print(Panel(final, title="FINAL ARTICLE", border_style="bold green"))


if __name__ == "__main__":
    main()
