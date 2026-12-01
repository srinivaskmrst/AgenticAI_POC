"""Orchestrator agent: plans the work and decides which specialist to call next.

The specialists are exposed to the orchestrator as *tools*. The LLM (as the orchestrator)
chooses which agent to delegate to, reads its output, and keeps going until the goal is met.
"""

import json

from rich.panel import Panel

from agents.base import assistant_turn, chat, console, function_tool
from agents.specialists import TEAM

SYSTEM_PROMPT = """You are the Orchestrator of a small team of AI agents.
Your team:
- researcher: gathers facts about a topic
- writer: writes an article from research notes and feedback
- reviewer: reviews a draft and replies APPROVED or REVISE with feedback

Accomplish the user's goal by delegating with the delegate_task tool, one step at a time.
Pass each agent everything it needs (agents do not see each other's output unless you include it).
If the reviewer says REVISE, send the draft and feedback back to the writer (at most 2 revisions).
When the work is approved, reply with the final article only."""

TOOLS = [
    function_tool(
        "delegate_task",
        "Send a task to one specialist agent and get its output back.",
        {"agent": "Which agent to use.", "task": "Full instructions and context for the agent."},
        enum={"agent": list(TEAM.keys())},
    )
]

MAX_STEPS = 10


def run_orchestrator(goal: str) -> str:
    console.print(Panel(goal, title="Goal", border_style="blue"))
    messages = [{"role": "user", "content": goal}]

    for step in range(1, MAX_STEPS + 1):
        reply = chat(SYSTEM_PROMPT, messages, tools=TOOLS)
        messages.append(assistant_turn(reply))

        if not reply.tool_calls:
            return (reply.content or "").strip()  # orchestrator is done

        for call in reply.tool_calls:
            args = json.loads(call.function.arguments)
            agent = TEAM[args["agent"]]
            console.print(f"\n[bold blue]Orchestrator (step {step})[/] -> delegating to [bold]{agent.name}[/]")
            output = agent.run(args["task"])
            messages.append({"role": "tool", "tool_call_id": call.id, "content": output})

    return "Stopped: reached the maximum number of steps."
